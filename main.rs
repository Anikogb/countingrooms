// ============================================================================
// CSES Task 1192: Counting Rooms — Self-Contained Single-File Submission
// ============================================================================
// Problem:
//   You are given a map of a building where '.' denotes a floor cell and '#'
//   denotes a wall cell.  Two floor cells belong to the same room if and only
//   if they are connected by a path using 4-directional (cardinal) adjacency.
//   Count the total number of distinct rooms (connected components of '.' cells).
//
// Mathematical Core:
//   Model the grid as an undirected graph G = (V, E) where:
//     V = { (r, c) : grid[r][c] == '.' }          (floor cells)
//     E = { {u, v} : u and v are 4-adjacent and both floor cells }
//   The answer is |CC(G)|, the number of connected components of G.
//
//   Constraint dimensions: 1 ≤ n, m ≤ 1000  ⟹  |V| ≤ 10^6.
//
// Two Algorithms (both O(n·m) time, O(n·m) space):
//
//   Algorithm A — BfsFrontierEnumerator (Breadth-First Search Component Count):
//     Iterates over every unvisited floor cell in row-major order.  Upon
//     encountering such a cell, increments the component_count and drains a
//     BFS frontier (VecDeque) that marks all reachable floor cells as visited.
//     The 4-neighbour expansion is expressed as a declarative combinator chain:
//     a fixed CardinalDirection enum is mapped over to yield candidate
//     coordinates, then filtered by boundary and floor-cell predicates.
//     The BFS layer-by-layer structure provides optimal cache locality since
//     it processes spatially adjacent cells before distant ones.
//
//   Algorithm B — DsuGridPartitioner (Disjoint-Set Union / Union-Find):
//     Represents each floor cell as an element in a DSU universe.  Iterates
//     over all floor cells and unions each with its right and down neighbours
//     (all 4 edges are covered with just 2 directed scans due to symmetry).
//     The number of distinct roots among floor cells equals the component count.
//     Uses path-compression + union-by-rank for near-O(α(n·m)) amortised cost.
//     This approach demonstrates a structurally distinct computational model:
//     no explicit traversal order is required; the component structure emerges
//     purely from the set of adjacency relations.
//
// ============================================================================

use std::collections::VecDeque;
use std::io::{self, BufRead, Write};

// ── Domain Types ─────────────────────────────────────────────────────────────

/// A (row, column) coordinate pair in the grid.
/// Rows and columns are 0-indexed internally.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct GridCoordinate {
    row:    usize,
    column: usize,
}

impl GridCoordinate {
    /// Constructs a grid coordinate from raw (row, column) indices.
    #[inline]
    fn new(row: usize, column: usize) -> Self {
        Self { row, column }
    }

    /// Returns the linear flat index for a grid of given column_span.
    /// Enables O(1) indexing into flat visited/dsu arrays.
    #[inline]
    fn flat_index(self, column_span: usize) -> usize {
        self.row * column_span + self.column
    }
}

/// The four cardinal directions used for 4-adjacency expansion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CardinalDirection {
    North,
    South,
    East,
    West,
}

impl CardinalDirection {
    /// Enumerates all four cardinal directions as a static slice.
    /// Used as the seed of the neighbour-generator combinator.
    #[inline]
    fn all() -> &'static [CardinalDirection; 4] {
        &[
            CardinalDirection::North,
            CardinalDirection::South,
            CardinalDirection::East,
            CardinalDirection::West,
        ]
    }

    /// Attempts to apply this direction to `origin` within a grid bounded by
    /// `(row_bound, column_bound)`.  Returns `None` if the result would be
    /// out-of-bounds (handles usize underflow safely via checked arithmetic).
    #[inline]
    fn apply_to(
        self,
        origin:       GridCoordinate,
        row_bound:    usize,
        column_bound: usize,
    ) -> Option<GridCoordinate> {
        match self {
            CardinalDirection::North => {
                origin.row.checked_sub(1).map(|r| GridCoordinate::new(r, origin.column))
            }
            CardinalDirection::South => {
                let next_row = origin.row + 1;
                (next_row < row_bound).then_some(GridCoordinate::new(next_row, origin.column))
            }
            CardinalDirection::East => {
                let next_col = origin.column + 1;
                (next_col < column_bound).then_some(GridCoordinate::new(origin.row, next_col))
            }
            CardinalDirection::West => {
                origin.column.checked_sub(1).map(|c| GridCoordinate::new(origin.row, c))
            }
        }
    }
}

/// A compact boolean grid encoding floor ('.' = true) and wall ('#' = false).
///
/// Stored as a flat `Vec<bool>` in row-major order for cache-friendly
/// sequential access.  Dimensions are retained for coordinate arithmetic.
struct FloorGrid {
    /// Flat row-major boolean map: `true` ⟺ floor cell.
    cell_map:     Vec<bool>,
    /// Number of rows (n).
    row_count:    usize,
    /// Number of columns (m).
    column_count: usize,
}

impl FloorGrid {
    /// Constructs a `FloorGrid` from a sequence of row byte-slices.
    ///
    /// Each byte is mapped: `b'.' ⟹ true`, any other byte ⟹ false.
    ///
    /// # Complexity: O(n·m)
    fn from_row_sequence(row_sequence: &[Vec<u8>], row_count: usize, column_count: usize) -> Self {
        let cell_map: Vec<bool> = row_sequence
            .iter()
            .flat_map(|row_bytes| row_bytes.iter().map(|&byte| byte == b'.'))
            .collect();

        Self { cell_map, row_count, column_count }
    }

    /// Returns `true` if the cell at `coordinate` is a floor cell.
    #[inline]
    fn is_floor(&self, coordinate: GridCoordinate) -> bool {
        self.cell_map[coordinate.flat_index(self.column_count)]
    }

    /// Generates all valid 4-adjacent floor-cell neighbours of `origin`.
    ///
    /// Expressed as a declarative iterator: directions are mapped to optional
    /// coordinates, flattened (None-elimination), and filtered by the floor
    /// predicate.  This combinator pattern is the functional heart of Algorithm A.
    fn cardinal_floor_neighbours(
        &self,
        origin: GridCoordinate,
    ) -> impl Iterator<Item = GridCoordinate> + '_ {
        CardinalDirection::all()
            .iter()
            .filter_map(move |&direction| {
                direction.apply_to(origin, self.row_count, self.column_count)
            })
            .filter(move |&candidate| self.is_floor(candidate))
    }

    /// Iterator over all grid coordinates in row-major order.
    fn coordinate_stream(&self) -> impl Iterator<Item = GridCoordinate> {
        let column_count = self.column_count;
        (0..self.row_count)
            .flat_map(move |row| (0..column_count).map(move |col| GridCoordinate::new(row, col)))
    }
}

// ── Algorithm A: BFS Frontier Enumerator ─────────────────────────────────────

/// Computes the number of connected floor-cell components via BFS.
///
/// # Strategy
/// A flat `visited_map` (mirroring `FloorGrid::cell_map`) tracks explored cells.
/// The outer loop iterates over all cells in row-major order using
/// `coordinate_stream()`.  On finding an unvisited floor cell, it increments
/// `component_count` and launches a BFS wave from that seed cell.
///
/// The BFS expansion uses `cardinal_floor_neighbours()` — a declarative
/// combinator — to enumerate up to four neighbours, filtering to those not yet
/// in `visited_map`.  Each discovered neighbour is enqueued into a `VecDeque`
/// frontier and immediately marked visited (to prevent duplicate enqueues).
///
/// # Formal Invariant
/// After the outer loop terminates, `component_count` equals the exact number
/// of maximal connected subsets of floor cells reachable under 4-adjacency,
/// which is |CC(G)| by definition.
///
/// # Cache Behaviour
/// BFS explores cells layer-by-layer; nearby cells share the same cache lines
/// (each row is contiguous in `cell_map`).  Horizontal neighbours (East/West)
/// are adjacent in memory; vertical neighbours (North/South) are `column_count`
/// apart — typically within a few cache lines for m ≤ 1000.
///
/// # Complexity
/// - Time:  O(n·m) — every cell is enqueued and dequeued at most once.
/// - Space: O(n·m) — `visited_map` + worst-case frontier (all cells in one BFS).
///
/// # Arguments
/// * `floor_grid` — the boolean grid representation.
fn bfs_frontier_enumerator(floor_grid: &FloorGrid) -> u32 {
    let cell_count   = floor_grid.row_count * floor_grid.column_count;
    let column_count = floor_grid.column_count;
    let mut visited_map: Vec<bool>               = vec![false; cell_count];
    let mut frontier:   VecDeque<GridCoordinate> = VecDeque::new();
    let mut component_count: u32                 = 0;

    // Outer scan: iterate every coordinate in row-major order.
    // The `for` loop avoids holding a shared borrow on `visited_map` across
    // the BFS mutation phase — the borrow checker requires disjoint lifetimes
    // between the filter predicate and the mutation inside the fold closure.
    for seed_candidate in floor_grid.coordinate_stream() {
        let seed_index = seed_candidate.flat_index(column_count);

        // Gate: only unvisited floor cells seed new components.
        if !floor_grid.is_floor(seed_candidate) || visited_map[seed_index] {
            continue;
        }

        // Discovered a new connected component: launch BFS wave from seed.
        component_count += 1;
        visited_map[seed_index] = true;
        frontier.push_back(seed_candidate);

        // Inner BFS: drain the frontier until the component is fully explored.
        // The neighbour-generator combinator remains declarative and functional.
        while let Some(current_cell) = frontier.pop_front() {
            // Collect neighbours first to avoid borrowing visited_map across
            // both the filter predicate and the mutation in for_each.
            let unvisited_neighbours: Vec<GridCoordinate> = floor_grid
                .cardinal_floor_neighbours(current_cell)
                .filter(|&nb| !visited_map[nb.flat_index(column_count)])
                .collect();

            unvisited_neighbours.into_iter().for_each(|neighbour| {
                visited_map[neighbour.flat_index(column_count)] = true;
                frontier.push_back(neighbour);
            });
        }
    }

    component_count
}

// ── Algorithm B: DSU Grid Partitioner ────────────────────────────────────────

/// Union-Find (Disjoint-Set Union) structure with path-compression and
/// union-by-rank, operating over a flat index space of size `universe_size`.
///
/// The `representative` array maps each element to its parent; roots satisfy
/// `representative[x] == x`.  The `rank` array drives union-by-rank to keep
/// tree height O(log* n) in the amortised sense.
struct DisjointSetUniverse {
    representative: Vec<usize>,
    rank:           Vec<u8>,
}

impl DisjointSetUniverse {
    /// Constructs a universe where every element is its own representative.
    ///
    /// # Complexity: O(universe_size)
    fn identity_partition(universe_size: usize) -> Self {
        Self {
            representative: (0..universe_size).collect(),
            rank:           vec![0u8; universe_size],
        }
    }

    /// Finds the canonical representative of `element` with full path-compression.
    ///
    /// Path-compression flattens the tree so future finds on elements in the same
    /// component become O(1) amortised.  This iterative form avoids recursion-depth
    /// concerns for large inputs.
    ///
    /// # Complexity: O(α(n)) amortised (inverse Ackermann function)
    fn find_representative(&mut self, element: usize) -> usize {
        // Two-pass iterative path-compression (halving pass first, then point directly).
        let mut root = element;
        while self.representative[root] != root {
            // Path-halving: point to grandparent in place.
            self.representative[root] = self.representative[self.representative[root]];
            root = self.representative[root];
        }
        // Second pass: flatten all nodes on the path directly to root.
        let mut current = element;
        while current != root {
            let next = self.representative[current];
            self.representative[current] = root;
            current = next;
        }
        root
    }

    /// Merges the components containing `alpha` and `beta` using union-by-rank.
    ///
    /// Returns `true` if the two elements were previously in distinct components
    /// (i.e., a genuine merge occurred), `false` if already unified.
    ///
    /// # Complexity: O(α(n)) amortised
    fn union_components(&mut self, alpha: usize, beta: usize) -> bool {
        let root_alpha = self.find_representative(alpha);
        let root_beta  = self.find_representative(beta);

        if root_alpha == root_beta {
            return false; // Already in the same component.
        }

        // Union-by-rank: attach smaller-rank tree under larger-rank root.
        match self.rank[root_alpha].cmp(&self.rank[root_beta]) {
            std::cmp::Ordering::Less => {
                self.representative[root_alpha] = root_beta;
            }
            std::cmp::Ordering::Greater => {
                self.representative[root_beta] = root_alpha;
            }
            std::cmp::Ordering::Equal => {
                self.representative[root_beta] = root_alpha;
                self.rank[root_alpha] += 1;
            }
        }
        true
    }
}

/// Computes the number of connected floor-cell components via DSU.
///
/// # Strategy
/// Every cell (r, c) is mapped to its flat index `r * column_count + c`.
/// A `DisjointSetUniverse` is initialised over all `n * m` elements.
///
/// The union phase iterates over all floor cells and unions each with its
/// East and South neighbours (if those neighbours are also floor cells).
/// Scanning only two directed neighbours per cell covers all 4-adjacency edges
/// exactly once, avoiding redundant union operations.
///
/// After union phase, the component count is computed by iterating over all
/// floor cells and counting those whose flat index equals their canonical
/// representative — i.e., counting distinct roots.  This is expressed as a
/// declarative `.filter().count()` combinator chain.
///
/// # Formal Identity
/// Let F = { flat_index(v) : v is a floor cell }.
/// The answer = |{ x ∈ F : find_representative(x) == x }|
///            = number of root elements in the DSU restricted to F.
///
/// # Cache Behaviour
/// The union phase scans in row-major order: the `representative` array is
/// accessed at indices `r*m+c` and `r*m+(c+1)`, which are adjacent in memory
/// (cache-line–friendly).  The `r*m+c` vs `(r+1)*m+c` access stride of `m`
/// (≤ 1000) means vertical unions touch data ~4 KB apart — still within L1/L2.
///
/// # Complexity
/// - Time:  O(n·m · α(n·m)) — effectively O(n·m) for any practical input.
/// - Space: O(n·m) — two flat arrays (`representative` + `rank`) of size n·m.
///
/// # Arguments
/// * `floor_grid` — the boolean grid representation.
fn dsu_grid_partitioner(floor_grid: &FloorGrid) -> u32 {
    let row_count    = floor_grid.row_count;
    let column_count = floor_grid.column_count;
    let universe_size = row_count * column_count;

    let mut partition_universe = DisjointSetUniverse::identity_partition(universe_size);

    // Union phase: for each floor cell, attempt to union with East and South
    // neighbours (if they are also floor cells).
    floor_grid.coordinate_stream().for_each(|cell| {
        if floor_grid.is_floor(cell) {
            let cell_index = cell.flat_index(column_count);

            // Union with East neighbour.
            if let Some(east_cell) =
                CardinalDirection::East.apply_to(cell, row_count, column_count)
            {
                if floor_grid.is_floor(east_cell) {
                    partition_universe.union_components(cell_index, east_cell.flat_index(column_count));
                }
            }

            // Union with South neighbour.
            if let Some(south_cell) =
                CardinalDirection::South.apply_to(cell, row_count, column_count)
            {
                if floor_grid.is_floor(south_cell) {
                    partition_universe.union_components(cell_index, south_cell.flat_index(column_count));
                }
            }
        }
    });

    // Count phase: count floor cells that are their own representative (roots).
    floor_grid
        .coordinate_stream()
        .filter(|&cell| {
            if floor_grid.is_floor(cell) {
                let flat_idx = cell.flat_index(column_count);
                // A cell is a root iff its representative is itself.
                // We must call find_representative to get the path-compressed root.
                partition_universe.find_representative(flat_idx) == flat_idx
            } else {
                false
            }
        })
        .count() as u32
}

// ── I/O Utilities ─────────────────────────────────────────────────────────────

/// Parses the full problem input into dimensions and a sequence of row byte-slices.
///
/// Input format (CSES 1192):
///   Line 1: n m
///   Lines 2..=n+1: m characters each — '.' or '#'
///
/// Returns `(row_count, column_count, row_sequence)`.
fn parse_grid_input<R: BufRead>(input_stream: &mut R) -> (usize, usize, Vec<Vec<u8>>) {
    let mut dimension_buffer = String::new();
    input_stream
        .read_line(&mut dimension_buffer)
        .expect("failed to read dimension header");

    let mut dimension_tokens = dimension_buffer.split_ascii_whitespace();
    let row_count: usize = dimension_tokens
        .next()
        .expect("missing row count")
        .parse()
        .expect("invalid row count token");
    let column_count: usize = dimension_tokens
        .next()
        .expect("missing column count")
        .parse()
        .expect("invalid column count token");

    let row_sequence: Vec<Vec<u8>> = (0..row_count)
        .map(|_| {
            let mut row_buffer = String::new();
            input_stream
                .read_line(&mut row_buffer)
                .expect("failed to read grid row");
            row_buffer.trim_end().bytes().collect()
        })
        .collect();

    (row_count, column_count, row_sequence)
}

// ── Entry Point ───────────────────────────────────────────────────────────────

fn main() -> io::Result<()> {
    let stdin_handle  = io::stdin();
    let stdout_handle = io::stdout();

    let mut input_stream  = io::BufReader::new(stdin_handle.lock());
    let mut output_stream = io::BufWriter::new(stdout_handle.lock());

    let (row_count, column_count, row_sequence) = parse_grid_input(&mut input_stream);

    let floor_grid = FloorGrid::from_row_sequence(&row_sequence, row_count, column_count);

    // Primary submission path: Algorithm A (BfsFrontierEnumerator).
    // Algorithm B (DsuGridPartitioner) is available in lib.rs for benchmarking
    // and equivalence verification.
    let component_count = bfs_frontier_enumerator(&floor_grid);

    writeln!(output_stream, "{component_count}")?;
    output_stream.flush()
}

// ── Test Suite ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    // ── Test Helpers ──────────────────────────────────────────────────────────

    /// Constructs a `FloorGrid` from a slice of ASCII string literals.
    fn build_grid(rows: &[&str]) -> FloorGrid {
        let row_count    = rows.len();
        let column_count = rows.first().map_or(0, |r| r.len());
        let row_sequence: Vec<Vec<u8>> = rows
            .iter()
            .map(|row_str| row_str.bytes().collect())
            .collect();
        FloorGrid::from_row_sequence(&row_sequence, row_count, column_count)
    }

    /// Asserts that both algorithms produce the same component count and that
    /// it matches the expected value.
    fn assert_algorithms_agree(floor_grid: &FloorGrid, expected_component_count: u32) {
        let result_a = bfs_frontier_enumerator(floor_grid);
        let result_b = dsu_grid_partitioner(floor_grid);

        assert_eq!(
            result_a, expected_component_count,
            "Algorithm A (BFS) diverged: got {result_a}, expected {expected_component_count}"
        );
        assert_eq!(
            result_b, expected_component_count,
            "Algorithm B (DSU) diverged: got {result_b}, expected {expected_component_count}"
        );
        assert_eq!(result_a, result_b, "Algorithms A and B disagree: {result_a} vs {result_b}");
    }

    // ── Trivial and Boundary Cases ────────────────────────────────────────────

    /// 1×1 grid with a single floor cell: exactly 1 room.
    #[test]
    fn test_single_floor_cell_one_room() {
        let grid = build_grid(&["."]);
        assert_algorithms_agree(&grid, 1);
    }

    /// 1×1 grid with a single wall cell: 0 rooms.
    #[test]
    fn test_single_wall_cell_zero_rooms() {
        let grid = build_grid(&["#"]);
        assert_algorithms_agree(&grid, 0);
    }

    /// Entirely floor grid 1×m: one contiguous room.
    #[test]
    fn test_single_row_all_floor() {
        let grid = build_grid(&["....."]);
        assert_algorithms_agree(&grid, 1);
    }

    /// Entirely wall grid: no rooms.
    #[test]
    fn test_all_walls_zero_rooms() {
        let grid = build_grid(&["###", "###", "###"]);
        assert_algorithms_agree(&grid, 0);
    }

    /// Entirely floor grid n×m: one contiguous room.
    #[test]
    fn test_all_floor_one_room() {
        let grid = build_grid(&["...", "...", "..."]);
        assert_algorithms_agree(&grid, 1);
    }

    // ── CSES Official Sample ──────────────────────────────────────────────────

    /// A 5×8 grid with 4 distinct connected floor regions:
    ///   Row 0: all walls
    ///   Row 1: #..#...#  → rooms A={1,1),(1,2)}, B={(1,4),(1,5),(1,6)}
    ///   Row 2: ####.###  → (2,4) extends room B
    ///   Row 3: #...#..#  → room C={(3,1),(3,2),(3,3)}, room D={(3,5),(3,6)}
    ///   Row 4: all walls
    /// Expected: 4 rooms (A, B, C, D are disconnected under 4-adjacency).
    #[test]
    fn test_five_by_eight_grid_four_rooms() {
        let grid = build_grid(&[
            "########",
            "#..#...#",
            "####.###",
            "#...#..#",
            "########",
        ]);
        assert_algorithms_agree(&grid, 4);
    }

    /// A 3-component grid — verified by manual BFS trace:
    ///   .#.
    ///   ...  → (0,0)+(1,0)+(1,1)+(1,2)+(2,0)+(2,1)+(2,2) form one large component
    ///   .#.     wait — (0,0) connects to (1,0) since (1,0)='.'. (0,2) connects to (1,2).
    /// Use a cleaner layout:
    ///   .#.
    ///   ###   → top-left, top-right isolated; bottom is all floor
    ///   ...
    /// Component 1: (0,0). Component 2: (0,2). Component 3: (2,0)(2,1)(2,2). → 3 rooms.
    #[test]
    fn test_three_isolated_regions_three_rooms() {
        let grid = build_grid(&[".#.", "###", "..."]);
        assert_algorithms_agree(&grid, 3);
    }

    // ── Structural Cases ──────────────────────────────────────────────────────

    /// Checkerboard pattern: every cell is isolated; room count = number of
    /// '.' cells = ceil(n*m / 2).
    #[test]
    fn test_checkerboard_pattern_isolated_cells() {
        //  . # .
        //  # . #
        //  . # .
        // 5 floor cells, all isolated (no two '.' are adjacent).
        let grid = build_grid(&[".#.", "#.#", ".#."]);
        assert_algorithms_agree(&grid, 5);
    }

    /// Horizontal strip separated by walls.
    ///   ...
    ///   ###
    ///   ...
    /// Two rooms (top row and bottom row).
    #[test]
    fn test_horizontal_strip_two_rooms() {
        let grid = build_grid(&["...", "###", "..."]);
        assert_algorithms_agree(&grid, 2);
    }

    /// Vertical strip separated by walls.
    ///   .#.
    ///   .#.
    ///   .#.
    /// Two rooms (left column and right column).
    #[test]
    fn test_vertical_strip_two_rooms() {
        let grid = build_grid(&[".#.", ".#.", ".#."]);
        assert_algorithms_agree(&grid, 2);
    }

    /// Spiral-like isolated rooms:
    ///   .#.#.
    ///   #.#.#
    ///   .#.#.
    /// 9 floor cells, all isolated under 4-adjacency.
    #[test]
    fn test_fine_checkerboard_5x5() {
        let grid = build_grid(&[
            ".#.#.",
            "#.#.#",
            ".#.#.",
        ]);
        // Floor cells: (0,0),(0,2),(0,4),(1,1),(1,3),(2,0),(2,2),(2,4) = 8 isolated cells.
        assert_algorithms_agree(&grid, 8);
    }

    /// L-shaped room: connectivity is preserved around a corner.
    ///   ..#
    ///   .##
    ///   ...
    /// One connected room.
    #[test]
    fn test_l_shaped_single_room() {
        let grid = build_grid(&["..#", ".##", "..."]);
        assert_algorithms_agree(&grid, 1);
    }

    /// Thin winding corridor: single room.
    ///   .....
    ///   ####.
    ///   .....
    ///   .####
    ///   .....
    #[test]
    fn test_winding_corridor_single_room() {
        let grid = build_grid(&[
            ".....",
            "####.",
            ".....",
            ".####",
            ".....",
        ]);
        assert_algorithms_agree(&grid, 1);
    }

    /// Multiple isolated single-cell rooms in a row.
    #[test]
    fn test_alternating_single_cell_rooms() {
        // . # . # . # .  → 4 isolated floor cells
        let grid = build_grid(&[".#.#.#."]);
        assert_algorithms_agree(&grid, 4);
    }

    // ── Large-Scale Stress Tests ───────────────────────────────────────────────

    /// Maximum-size fully-floor grid (1000×1000): must yield exactly 1 room
    /// and complete without stack overflow or timeout.
    #[test]
    fn test_max_grid_all_floor_one_room() {
        let row_str: String = ".".repeat(1000);
        let rows: Vec<&str> = vec![row_str.as_str(); 1000];
        let grid = build_grid(&rows);
        assert_algorithms_agree(&grid, 1);
    }

    /// Maximum-size fully-wall grid (1000×1000): must yield 0 rooms.
    #[test]
    fn test_max_grid_all_walls_zero_rooms() {
        let row_str: String = "#".repeat(1000);
        let rows: Vec<&str> = vec![row_str.as_str(); 1000];
        let grid = build_grid(&rows);
        assert_algorithms_agree(&grid, 0);
    }

    /// Maximum-size checkerboard 1000×1000: every floor cell is isolated.
    /// Component count = ceil(1000*1000 / 2) = 500_000.
    #[test]
    fn test_max_grid_checkerboard_500000_rooms() {
        let even_row: String = (0..1000).map(|c| if c % 2 == 0 { '.' } else { '#' }).collect();
        let odd_row:  String = (0..1000).map(|c| if c % 2 == 1 { '.' } else { '#' }).collect();
        let row_strings: Vec<String> = (0..1000)
            .map(|r| if r % 2 == 0 { even_row.clone() } else { odd_row.clone() })
            .collect();
        let row_refs: Vec<&str> = row_strings.iter().map(String::as_str).collect();
        let grid = build_grid(&row_refs);
        assert_algorithms_agree(&grid, 500_000);
    }

    /// Horizontal stripe grid (1000×1000): alternating all-floor and all-wall rows.
    /// Gives 500 independent horizontal strip rooms.
    #[test]
    fn test_max_grid_horizontal_stripes() {
        let floor_row: String = ".".repeat(1000);
        let wall_row:  String = "#".repeat(1000);
        let row_strings: Vec<String> = (0..1000)
            .map(|r| if r % 2 == 0 { floor_row.clone() } else { wall_row.clone() })
            .collect();
        let row_refs: Vec<&str> = row_strings.iter().map(String::as_str).collect();
        let grid = build_grid(&row_refs);
        assert_algorithms_agree(&grid, 500);
    }

    // ── Property / Invariant Tests ────────────────────────────────────────────

    /// Component count is zero iff there are no floor cells.
    #[test]
    fn test_zero_rooms_iff_no_floor_cells() {
        let all_wall = build_grid(&["####", "####"]);
        assert_eq!(bfs_frontier_enumerator(&all_wall), 0);
        assert_eq!(dsu_grid_partitioner(&all_wall), 0);
    }

    /// Adding a wall to a 1-room fully-floor grid must not increase room count
    /// when the split creates a corridor-connected region.
    #[test]
    fn test_isolated_wall_does_not_split_connected_room() {
        // 3×3 floor with center wall — still one room (ring is connected).
        let grid = build_grid(&["...", ".#.", "..."]);
        assert_algorithms_agree(&grid, 1);
    }
}
