// lib.rs — Public re-export of both algorithms for Criterion benchmark harness.
// The canonical implementations live in main.rs; this shim mirrors the types
// and functions with full `pub` visibility so the benches/ crate can import them
// without duplication.

/// Public module mirroring the two algorithms from main.rs with full visibility.
pub mod counting_rooms {

    // ── Domain Types ──────────────────────────────────────────────────────────

    /// A (row, column) coordinate pair in the grid.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct GridCoordinate {
        pub row:    usize,
        pub column: usize,
    }

    impl GridCoordinate {
        #[inline]
        pub fn new(row: usize, column: usize) -> Self {
            Self { row, column }
        }

        #[inline]
        pub fn flat_index(self, column_span: usize) -> usize {
            self.row * column_span + self.column
        }
    }

    /// The four cardinal directions used for 4-adjacency expansion.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum CardinalDirection {
        North,
        South,
        East,
        West,
    }

    impl CardinalDirection {
        #[inline]
        pub fn all() -> &'static [CardinalDirection; 4] {
            &[
                CardinalDirection::North,
                CardinalDirection::South,
                CardinalDirection::East,
                CardinalDirection::West,
            ]
        }

        #[inline]
        pub fn apply_to(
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
                    let r = origin.row + 1;
                    (r < row_bound).then_some(GridCoordinate::new(r, origin.column))
                }
                CardinalDirection::East => {
                    let c = origin.column + 1;
                    (c < column_bound).then_some(GridCoordinate::new(origin.row, c))
                }
                CardinalDirection::West => {
                    origin.column.checked_sub(1).map(|c| GridCoordinate::new(origin.row, c))
                }
            }
        }
    }

    /// Compact boolean grid (row-major flat storage).
    pub struct FloorGrid {
        pub cell_map:     Vec<bool>,
        pub row_count:    usize,
        pub column_count: usize,
    }

    impl FloorGrid {
        /// Constructs a `FloorGrid` from a sequence of row byte-slices.
        pub fn from_row_sequence(
            row_sequence: &[Vec<u8>],
            row_count:    usize,
            column_count: usize,
        ) -> Self {
            let cell_map: Vec<bool> = row_sequence
                .iter()
                .flat_map(|row| row.iter().map(|&b| b == b'.'))
                .collect();
            Self { cell_map, row_count, column_count }
        }

        #[inline]
        pub fn is_floor(&self, coordinate: GridCoordinate) -> bool {
            self.cell_map[coordinate.flat_index(self.column_count)]
        }

        pub fn cardinal_floor_neighbours(
            &self,
            origin: GridCoordinate,
        ) -> impl Iterator<Item = GridCoordinate> + '_ {
            CardinalDirection::all()
                .iter()
                .filter_map(move |&d| d.apply_to(origin, self.row_count, self.column_count))
                .filter(move |&c| self.is_floor(c))
        }

        pub fn coordinate_stream(&self) -> impl Iterator<Item = GridCoordinate> {
            let col = self.column_count;
            (0..self.row_count)
                .flat_map(move |r| (0..col).map(move |c| GridCoordinate::new(r, c)))
        }
    }

    // ── Benchmark Input Generators ────────────────────────────────────────────

    /// Generates a fully-floor grid of the given dimensions.
    /// Represents the best-case for BFS (single large BFS wave, maximal queue usage).
    pub fn generate_full_floor_grid(row_count: usize, column_count: usize) -> FloorGrid {
        let cell_map = vec![true; row_count * column_count];
        FloorGrid { cell_map, row_count, column_count }
    }

    /// Generates a checkerboard grid of the given dimensions.
    /// Every floor cell is isolated: worst-case for BFS (n·m/2 separate BFS waves),
    /// but average-case for DSU (many singleton components).
    pub fn generate_checkerboard_grid(row_count: usize, column_count: usize) -> FloorGrid {
        let cell_map: Vec<bool> = (0..row_count)
            .flat_map(|r| (0..column_count).map(move |c| (r + c) % 2 == 0))
            .collect();
        FloorGrid { cell_map, row_count, column_count }
    }

    /// Generates a horizontal-stripe grid (alternating floor and wall rows).
    /// Intermediate component count; exercises row-boundary BFS transitions.
    pub fn generate_stripe_grid(row_count: usize, column_count: usize) -> FloorGrid {
        let cell_map: Vec<bool> = (0..row_count)
            .flat_map(|r| vec![r % 2 == 0; column_count])
            .collect();
        FloorGrid { cell_map, row_count, column_count }
    }

    // ── Algorithm A: BFS Frontier Enumerator ──────────────────────────────────

    pub fn bfs_frontier_enumerator(floor_grid: &FloorGrid) -> u32 {
        use std::collections::VecDeque;
        let cell_count   = floor_grid.row_count * floor_grid.column_count;
        let column_count = floor_grid.column_count;
        let mut visited_map: Vec<bool>               = vec![false; cell_count];
        let mut frontier:   VecDeque<GridCoordinate> = VecDeque::new();
        let mut component_count: u32                 = 0;

        for seed_candidate in floor_grid.coordinate_stream() {
            let seed_index = seed_candidate.flat_index(column_count);
            if !floor_grid.is_floor(seed_candidate) || visited_map[seed_index] {
                continue;
            }
            component_count += 1;
            visited_map[seed_index] = true;
            frontier.push_back(seed_candidate);
            while let Some(current) = frontier.pop_front() {
                let unvisited: Vec<GridCoordinate> = floor_grid
                    .cardinal_floor_neighbours(current)
                    .filter(|&nb| !visited_map[nb.flat_index(column_count)])
                    .collect();
                unvisited.into_iter().for_each(|nb| {
                    visited_map[nb.flat_index(column_count)] = true;
                    frontier.push_back(nb);
                });
            }
        }
        component_count
    }

    // ── Algorithm B: DSU Grid Partitioner ─────────────────────────────────────

    pub struct DisjointSetUniverse {
        pub representative: Vec<usize>,
        pub rank:           Vec<u8>,
    }

    impl DisjointSetUniverse {
        pub fn identity_partition(universe_size: usize) -> Self {
            Self {
                representative: (0..universe_size).collect(),
                rank:           vec![0u8; universe_size],
            }
        }

        pub fn find_representative(&mut self, element: usize) -> usize {
            let mut root = element;
            while self.representative[root] != root {
                self.representative[root] = self.representative[self.representative[root]];
                root = self.representative[root];
            }
            let mut current = element;
            while current != root {
                let next = self.representative[current];
                self.representative[current] = root;
                current = next;
            }
            root
        }

        pub fn union_components(&mut self, alpha: usize, beta: usize) -> bool {
            let ra = self.find_representative(alpha);
            let rb = self.find_representative(beta);
            if ra == rb {
                return false;
            }
            match self.rank[ra].cmp(&self.rank[rb]) {
                std::cmp::Ordering::Less    => { self.representative[ra] = rb; }
                std::cmp::Ordering::Greater => { self.representative[rb] = ra; }
                std::cmp::Ordering::Equal   => {
                    self.representative[rb] = ra;
                    self.rank[ra] += 1;
                }
            }
            true
        }
    }

    pub fn dsu_grid_partitioner(floor_grid: &FloorGrid) -> u32 {
        let row_count    = floor_grid.row_count;
        let column_count = floor_grid.column_count;
        let mut universe = DisjointSetUniverse::identity_partition(row_count * column_count);

        floor_grid.coordinate_stream().for_each(|cell| {
            if floor_grid.is_floor(cell) {
                let cell_idx = cell.flat_index(column_count);
                if let Some(east) =
                    CardinalDirection::East.apply_to(cell, row_count, column_count)
                {
                    if floor_grid.is_floor(east) {
                        universe.union_components(cell_idx, east.flat_index(column_count));
                    }
                }
                if let Some(south) =
                    CardinalDirection::South.apply_to(cell, row_count, column_count)
                {
                    if floor_grid.is_floor(south) {
                        universe.union_components(cell_idx, south.flat_index(column_count));
                    }
                }
            }
        });

        floor_grid
            .coordinate_stream()
            .filter(|&cell| {
                if floor_grid.is_floor(cell) {
                    let idx = cell.flat_index(column_count);
                    universe.find_representative(idx) == idx
                } else {
                    false
                }
            })
            .count() as u32
    }
}
