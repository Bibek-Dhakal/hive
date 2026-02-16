"""
Reproduction test for #4566: Token undercounting in retry paths
Issue: https://github.com/adenhq/hive/issues/4566
Branch: fix/token-accounting-4566
Author: @FutureStar8366

Expected Bug:
- If an LLM node makes 3 calls (initial + 2 retries)
- And each uses ~100 tokens
- Total SHOULD BE: 300 tokens
- Bug: Only reports final call (~100 tokens)

Run with: uv run python test_reproduce_4566.py
"""

import asyncio
import sys
from pathlib import Path

# Add core to path
sys.path.insert(0, str(Path(__file__).parent / "core"))


async def reproduce_bug():
    """
    Attempt to demonstrate the token undercounting bug.
    """
    print("=" * 70)
    print("REPRODUCING #4566: Token Undercounting in LLMNode")
    print("=" * 70)

    # Method 1: Inspect the code directly
    print("\n[METHOD 1] Code Inspection")
    print("-" * 70)

    node_file = Path("core/framework/graph/node.py")
    if not node_file.exists():
        print(f"❌ File not found: {node_file}")
        return

    content = node_file.read_text(encoding='utf-8')

    # Find the problematic patterns
    issues_found = []

    # Issue 1: Accumulator initialization location
    if "total_input_tokens = 0" in content:
        # Find where it's initialized
        lines = content.split('\n')
        for i, line in enumerate(lines, 1):
            if "total_input_tokens = 0" in line:
                print(f"✓ Found accumulator initialization at line {i}")
                # Check if it's inside the validation loop
                context_start = max(0, i - 10)
                context = '\n'.join(lines[context_start:i])
                if "while True:" in context or "for attempt" in context:
                    issues_found.append(f"⚠️  Line {i}: Accumulator inside loop (misses early calls)")
                else:
                    print(f"  ✓ Appears to be at function start (good)")

    # Issue 2: record_outcome using wrong tokens
    if "record_outcome" in content:
        lines = content.split('\n')
        for i, line in enumerate(lines, 1):
            if "record_outcome" in line:
                # Look for the tokens_used parameter in next few lines
                context = '\n'.join(lines[i:min(i + 10, len(lines))])
                if "tokens_used=response.input_tokens + response.output_tokens" in context:
                    issues_found.append(f"⚠️  Line ~{i}: record_outcome uses 'response' tokens, not 'total'")
                elif "tokens_used=total_input_tokens + total_output_tokens" in context:
                    print(f"  ✓ Line {i}: record_outcome uses total tokens (good)")

    # Issue 3: Compaction retries before accumulator
    compaction_line = None
    accumulator_line = None
    lines = content.split('\n')
    for i, line in enumerate(lines, 1):
        if "compaction" in line.lower() and "retry" in line.lower():
            compaction_line = i
        if "total_input_tokens = 0" in line:
            accumulator_line = i

    if compaction_line and accumulator_line:
        if compaction_line < accumulator_line:
            issues_found.append(
                f"⚠️  Compaction at line {compaction_line} happens BEFORE accumulator init at {accumulator_line}")

    # Report findings
    print("\n[FINDINGS]")
    print("-" * 70)
    if issues_found:
        print(f"❌ Found {len(issues_found)} bug patterns:\n")
        for issue in issues_found:
            print(f"  {issue}")
        print("\n✅ Bug confirmed: Token accounting is incomplete")
    else:
        print("✓ No obvious bugs found (might be already fixed)")

    # Method 2: Try to run an actual LLM node (if possible)
    print("\n[METHOD 2] Runtime Testing")
    print("-" * 70)
    print("ℹ️  Skipping runtime test (requires full agent setup)")
    print("   Manual test: Run any agent with --verbose and check token counts")

    print("\n" + "=" * 70)
    print("REPRODUCTION COMPLETE")
    print("=" * 70)
    print("\nNext steps:")
    print("1. Review the issues found above")
    print("2. Examine core/framework/graph/node.py manually")
    print("3. Compare with closed PR #4602 (commit 245fbc5)")
    print("4. Implement fix with proper test coverage")


if __name__ == "__main__":
    asyncio.run(reproduce_bug())
