"""Phase 3: Logic solver unit tests (no device, no video)."""

from __future__ import annotations

from logic_solver import LogicSolver


def print_board(board: list[list[int]]) -> None:
    for row in board:
        print("  " + " ".join(f"{v:2d}" for v in row))


def run_test(
    name: str,
    board: list[list[int]],
    expected: tuple[tuple[int, int], tuple[int, int]] | None,
    *,
    allow_swap_empty: bool = False,
) -> bool:
    print(f"\n=== {name} ===")
    print("Input board:")
    print_board(board)
    solver = LogicSolver(allow_swap_empty=allow_swap_empty)
    move = solver.find_best_move(board)
    print(f"Best move: {move}")
    if move == expected:
        print("✓ PASS")
        return True
    print(f"✗ FAIL (expected {expected})")
    return False


def main() -> int:
    all_pass = True

    # Test 1: Horizontal 3-match by swapping right (non-empty tiles)
    board1 = [
        [1, 1, 2, 1],
        [3, 4, 5, 6],
        [4, 5, 6, 3],
        [5, 6, 3, 4],
    ]
    all_pass &= run_test("Horizontal 3-match (swap right)", board1, ((0, 2), (0, 3)))

    # Test 2: Vertical 4-match by swapping horizontal at row 2
    board2 = [
        [1, 2, 3, 4],
        [1, 3, 4, 5],
        [2, 1, 5, 6],
        [1, 4, 6, 2],
    ]
    all_pass &= run_test("Vertical 4-match (swap horizontal)", board2, ((2, 0), (2, 1)))

    # Test 3: Board with valid move (checkerboard)
    board3 = [
        [1, 2, 1, 2],
        [2, 1, 2, 1],
        [1, 2, 1, 2],
        [2, 1, 2, 1],
    ]
    all_pass &= run_test("Board with valid move", board3, ((2, 2), (3, 2)))

    # Test 4: All zeros
    board4 = [
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
    ]
    all_pass &= run_test("All zeros", board4, None)

    # Test 5: Background pre-existing match must NOT make unrelated swaps valid
    board5 = [
        [1, 2, 3, 4],
        [3, 4, 1, 2],
        [2, 1, 4, 3],
        [5, 5, 5, 5],
    ]
    all_pass &= run_test("Ignore unrelated background match", board5, None)

    # Test 6: Empty-cell swap forbidden by default, allowed when opted in
    board6 = [
        [1, 0, 1, 1],
        [2, 3, 4, 5],
        [3, 4, 5, 2],
        [4, 5, 2, 3],
    ]
    all_pass &= run_test("Disallow swap with 0 by default", board6, None, allow_swap_empty=False)
    all_pass &= run_test(
        "Allow swap with 0 when enabled",
        board6,
        ((0, 0), (0, 1)),
        allow_swap_empty=True,
    )

    # Test 7: 5-match (+1000) must beat T-shape (+500, no double counting!)
    board7 = [
        [1, 1, 2, 1, 1],
        [3, 4, 1, 5, 6],
        [4, 6, 3, 6, 4],
        [5, 3, 6, 2, 3],
        [2, 5, 3, 5, 2],
    ]
    all_pass &= run_test("5-match beats everything", board7, ((0, 2), (1, 2)))

    print("\n" + "=" * 40)
    if all_pass:
        print("ALL TESTS PASSED")
        return 0
    print("SOME TESTS FAILED")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())