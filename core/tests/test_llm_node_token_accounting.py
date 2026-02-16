"""
Unit tests for LLMNode token accounting across retries.

Tests that token usage is correctly accumulated across:
- Initial LLM calls
- Compaction retries (when the response is truncated)
- Validation retries (when Pydantic validation fails)

Fixes #4566
"""

from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import BaseModel, Field

from framework.graph.node import LLMNode, NodeContext, NodeSpec, SharedMemory
from framework.runtime.core import Runtime


class MockLLMResponse:
    """Mock LLM response for testing."""

    def __init__(self, content: str, input_tokens: int, output_tokens: int, stop_reason: str = "end_turn"):
        self.content = content
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.stop_reason = stop_reason


class SampleOutputModel(BaseModel):
    """Sample Pydantic model for validation tests."""
    result: str = Field(..., description="The result")
    count: int = Field(..., ge=0, description="A count")


@pytest.fixture
def mock_runtime():
    """Create a mock Runtime."""
    runtime = Mock(spec=Runtime)
    runtime.decide = Mock(return_value="decision_123")
    runtime.record_outcome = Mock()
    runtime.set_node = Mock()
    return runtime


@pytest.fixture
def mock_llm():
    """Create a mock LLM provider."""
    llm = AsyncMock()
    llm.model = "gpt-3.5-turbo"
    return llm


@pytest.fixture
def base_node_spec():
    """Create a base NodeSpec for testing."""
    return NodeSpec(
        id="test_node",
        name="Test Node",
        description="Test node for token accounting",
        node_type="llm_generate",
        output_keys=["result"],
    )


@pytest.fixture
def base_context(mock_runtime, mock_llm, base_node_spec):
    """Create a base NodeContext for testing."""
    return NodeContext(
        runtime=mock_runtime,
        node_id="test_node",
        node_spec=base_node_spec,
        memory=SharedMemory(),
        llm=mock_llm,
    )


@pytest.mark.asyncio
async def test_token_accounting_single_call(base_context, mock_llm):
    """Test that tokens are correctly counted for a single LLM call."""
    # Setup
    node = LLMNode()
    mock_llm.acomplete = AsyncMock(return_value=MockLLMResponse(
        content='{"result": "success"}',
        input_tokens=100,
        output_tokens=50,
        stop_reason="end_turn"
    ))

    # Execute
    result = await node.execute(base_context)

    # Assert
    assert result.success is True
    assert result.tokens_used == 150  # 100 + 50

    # Verify runtime.record_outcome was called with correct total
    base_context.runtime.record_outcome.assert_called_once()
    call_kwargs = base_context.runtime.record_outcome.call_args.kwargs
    assert call_kwargs["tokens_used"] == 150


@pytest.mark.asyncio
async def test_token_accounting_with_compaction_retry(base_context, mock_llm):
    """Test that tokens are accumulated across compaction retries."""
    # Setup
    node = LLMNode(max_compaction_retries=2)

    # First call: truncated response (triggers compaction)
    # Second call: successful response
    mock_llm.acomplete = AsyncMock(side_effect=[
        MockLLMResponse(
            content='{"result": "truncated',  # Incomplete JSON
            input_tokens=100,
            output_tokens=50,
            stop_reason="max_tokens"  # Triggers compaction
        ),
        MockLLMResponse(
            content='{"result": "success"}',
            input_tokens=120,
            output_tokens=60,
            stop_reason="end_turn"
        ),
    ])

    # Execute
    result = await node.execute(base_context)

    # Assert
    assert result.success is True
    # Total tokens = initial (100 + 50) + compaction retry (120 + 60) = 330
    assert result.tokens_used == 330

    # Verify runtime.record_outcome was called with correct total
    call_kwargs = base_context.runtime.record_outcome.call_args.kwargs
    assert call_kwargs["tokens_used"] == 330


@pytest.mark.asyncio
async def test_token_accounting_with_validation_retry(base_context, mock_llm):
    """Test that tokens are accumulated across validation retries."""
    # Setup - use Pydantic validation
    base_context.node_spec.output_model = SampleOutputModel
    base_context.node_spec.max_validation_retries = 2

    node = LLMNode()

    # First call: invalid data (missing required field)
    # Second call: valid data
    mock_llm.acomplete = AsyncMock(side_effect=[
        MockLLMResponse(
            content='{"result": "test"}',  # Missing 'count' field
            input_tokens=100,
            output_tokens=50,
            stop_reason="end_turn"
        ),
        MockLLMResponse(
            content='{"result": "test", "count": 5}',  # Valid
            input_tokens=110,
            output_tokens=55,
            stop_reason="end_turn"
        ),
    ])

    # Execute
    result = await node.execute(base_context)

    # Assert
    assert result.success is True
    # Total tokens = initial (100 + 50) + validation retry (110 + 55) = 315
    assert result.tokens_used == 315

    # Verify runtime.record_outcome was called with correct total
    call_kwargs = base_context.runtime.record_outcome.call_args.kwargs
    assert call_kwargs["tokens_used"] == 315


@pytest.mark.asyncio
async def test_token_accounting_compaction_then_validation_retries(base_context, mock_llm):
    """Test token accumulation across both compaction AND validation retries."""
    # Setup
    base_context.node_spec.output_model = SampleOutputModel
    base_context.node_spec.max_validation_retries = 1

    node = LLMNode(max_compaction_retries=1)

    # Call sequence:
    # 1. Initial: truncated (triggers compaction)
    # 2. Compaction retry: invalid validation (triggers validation retry)
    # 3. Validation retry: success
    mock_llm.acomplete = AsyncMock(side_effect=[
        MockLLMResponse(
            content='{"result": "truncated',
            input_tokens=100,
            output_tokens=50,
            stop_reason="max_tokens"  # Triggers compaction
        ),
        MockLLMResponse(
            content='{"result": "test"}',  # Missing 'count'
            input_tokens=120,
            output_tokens=60,
            stop_reason="end_turn"  # But validation fails
        ),
        MockLLMResponse(
            content='{"result": "test", "count": 5}',  # Valid
            input_tokens=130,
            output_tokens=65,
            stop_reason="end_turn"
        ),
    ])

    # Execute
    result = await node.execute(base_context)

    # Assert
    assert result.success is True
    # Total = initial (100+50) + compaction (120+60) + validation (130+65) = 525
    assert result.tokens_used == 525

    # Verify runtime.record_outcome was called with correct total
    call_kwargs = base_context.runtime.record_outcome.call_args.kwargs
    assert call_kwargs["tokens_used"] == 525


@pytest.mark.asyncio
async def test_token_accounting_on_validation_failure(base_context, mock_llm):
    """Test that tokens are counted even when validation fails after max retries."""
    # Setup
    base_context.node_spec.output_model = SampleOutputModel
    base_context.node_spec.max_validation_retries = 1

    node = LLMNode()

    # All calls return invalid data (missing 'count' field)
    mock_llm.acomplete = AsyncMock(side_effect=[
        MockLLMResponse(
            content='{"result": "test"}',  # Invalid
            input_tokens=100,
            output_tokens=50,
            stop_reason="end_turn"
        ),
        MockLLMResponse(
            content='{"result": "test"}',  # Still invalid
            input_tokens=110,
            output_tokens=55,
            stop_reason="end_turn"
        ),
    ])

    # Execute
    result = await node.execute(base_context)

    # Assert - should fail but still count tokens
    assert result.success is False
    assert "Pydantic validation failed" in result.error
    # Total tokens = initial (100 + 50) + retry (110 + 55) = 315
    assert result.tokens_used == 315

    # Verify runtime.record_outcome was called with correct total
    call_kwargs = base_context.runtime.record_outcome.call_args.kwargs
    assert call_kwargs["tokens_used"] == 315


@pytest.mark.asyncio
async def test_token_accounting_with_tool_use(base_context, mock_llm):
    """Test token accounting works with tool use (acomplete_with_tools)."""
    # Setup
    base_context.node_spec.node_type = "llm_tool_use"
    base_context.available_tools = [Mock(name="test_tool")]

    def mock_tool_executor(tool_use):
        """Mock tool executor."""
        from framework.llm.provider import ToolResult
        return ToolResult(content="tool result")

    node = LLMNode(tool_executor=mock_tool_executor)

    mock_llm.acomplete_with_tools = AsyncMock(return_value=MockLLMResponse(
        content='{"result": "success"}',
        input_tokens=150,
        output_tokens=75,
        stop_reason="end_turn"
    ))

    # Execute
    result = await node.execute(base_context)

    # Assert
    assert result.success is True
    assert result.tokens_used == 225  # 150 + 75


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
