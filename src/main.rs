use nannou::prelude::*;
use nannou::rand::{rngs::StdRng, Rng, SeedableRng};
use nannou::rand::seq::SliceRandom;
use std::collections::{HashMap, VecDeque};

const GRID_W: i32 = 120;
const GRID_H: i32 = 90;
const CELL_SIZE: f32 = 8.0;
const INITIAL_INDIVIDUALS: usize = 18;
const INITIAL_SEED_ENERGY: i32 = 3;
const ENERGY_CAP: i32 = 1024;

const CELL_MAINTENANCE: i32 = 1;
const GROWTH_TIP_MAINTENANCE: i32 = 2;
const FLOWER_MAINTENANCE: i32 = 2;
const SEED_MAINTENANCE_READY: i32 = 1;
const BUILD_COST: i32 = 1;

const ROOT_ORGANIC_CONSUME_GAIN: i32 = 5;
const GROWTH_TIP_ORGANIC_CONSUME_GAIN: i32 = ROOT_ORGANIC_CONSUME_GAIN;
const LEAF_ENERGY_GAIN: i32 = 6;
const LEAF_ENERGY_GAIN_CROWDED: i32 = 4;

const ORGANIC_CAP: u8 = 15;
const DEATH_ORGANIC_CENTER_BOOST: u8 = 2;
const DEATH_ORGANIC_NEIGHBOR_BOOST: u8 = 1;

const GENE_FORWARD_BIAS_MIN: f32 = 0.60;
const GENE_FORWARD_BIAS_MAX: f32 = 0.90;
const GENE_BRANCH_CHANCE_MIN: f32 = 0.05;
const GENE_BRANCH_CHANCE_MAX: f32 = 0.20;
const GENE_GERMINATION_TURNS_MIN: u16 = 3;
const GENE_GERMINATION_TURNS_MAX: u16 = 20;
const GENE_LEAF_CHANCE_MIN: f32 = 0.1;
const GENE_LEAF_CHANCE_MAX: f32 = 0.9;
const GENE_FLOWER_CHANCE_MIN: f32 = 0.01;
const GENE_FLOWER_CHANCE_MAX: f32 = 0.04;
const GENE_ROOT_CHANCE_MIN: f32 = 0.1;
const GENE_ROOT_CHANCE_MAX: f32 = 0.5;

const GENE_MUTATION_F32_DELTA: f32 = 0.03;
const GENE_MUTATION_U16_DELTA: i32 = 2;

fn main() {
    nannou::app(model).update(update).run();
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ViewMode {
    Normal,
    Organic,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Dir {
    Up,
    Right,
    Down,
    Left,
}

impl Dir {
    fn delta(self) -> (i32, i32) {
        match self {
            Dir::Up => (0, 1),
            Dir::Right => (1, 0),
            Dir::Down => (0, -1),
            Dir::Left => (-1, 0),
        }
    }

    fn opposite(self) -> Dir {
        match self {
            Dir::Up => Dir::Down,
            Dir::Right => Dir::Left,
            Dir::Down => Dir::Up,
            Dir::Left => Dir::Right,
        }
    }

    fn all() -> [Dir; 4] {
        [Dir::Up, Dir::Right, Dir::Down, Dir::Left]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CellKind {
    Empty,
    Root,
    Branch { conn: u8 },
    GrowthTip { dir: Dir },
    Leaf,
    Flower { age: u8, launch_dir: Dir },
    Seed { germination_left: u16 },
}

#[derive(Clone, Copy, Debug)]
struct Cell {
    kind: CellKind,
    organic: u8,
    individual_id: Option<u32>,
}

impl Cell {
    fn empty() -> Self {
        Self {
            kind: CellKind::Empty,
            organic: 0,
            individual_id: None,
        }
    }

    fn is_plant_cell(self) -> bool {
        self.kind != CellKind::Empty
    }
}

#[derive(Clone, Copy, Debug)]
struct Gene {
    forward_bias: f32,
    branch_chance: f32,
    germination_turns: u16,
    leaf_chance: f32,
    flower_chance: f32,
    root_chance: f32,
}

#[derive(Clone, Debug)]
struct Individual {
    id: u32,
    gene: Gene,
    energy: i32,
}

struct Model {
    grid: Grid,
    individuals: HashMap<u32, Individual>,
    next_id: u32,
    rng: StdRng,
    view_mode: ViewMode,
    steps_per_frame: u32,
    tick: u64,
}

#[derive(Clone)]
struct Grid {
    w: i32,
    h: i32,
    cells: Vec<Cell>,
}

impl Grid {
    fn new(w: i32, h: i32) -> Self {
        let mut cells = Vec::with_capacity((w * h) as usize);
        for _ in 0..(w * h) {
            cells.push(Cell::empty());
        }
        Self { w, h, cells }
    }

    fn in_bounds(&self, x: i32, y: i32) -> bool {
        x >= 0 && x < self.w && y >= 0 && y < self.h
    }

    fn idx(&self, x: i32, y: i32) -> usize {
        (y * self.w + x) as usize
    }

    fn get(&self, x: i32, y: i32) -> Cell {
        self.cells[self.idx(x, y)]
    }

    fn get_mut(&mut self, x: i32, y: i32) -> &mut Cell {
        let i = self.idx(x, y);
        &mut self.cells[i]
    }

    fn neighbors4(&self, x: i32, y: i32) -> [(i32, i32, Dir); 4] {
        [
            (x, y + 1, Dir::Up),
            (x + 1, y, Dir::Right),
            (x, y - 1, Dir::Down),
            (x - 1, y, Dir::Left),
        ]
    }

    fn neighbors9(&self, x: i32, y: i32) -> [(i32, i32); 9] {
        [
            (x - 1, y - 1),
            (x, y - 1),
            (x + 1, y - 1),
            (x - 1, y),
            (x, y),
            (x + 1, y),
            (x - 1, y + 1),
            (x, y + 1),
            (x + 1, y + 1),
        ]
    }

    fn leaf_count_in_5x5(&self, x: i32, y: i32) -> usize {
        let mut count = 0usize;
        for dy in -2..=2 {
            for dx in -2..=2 {
                let nx = x + dx;
                let ny = y + dy;
                if !self.in_bounds(nx, ny) {
                    continue;
                }
                if self.get(nx, ny).kind == CellKind::Leaf {
                    count += 1;
                }
            }
        }
        count
    }

    fn has_leaf_in_radius1(&self, x: i32, y: i32) -> bool {
        for dy in -1..=1 {
            for dx in -1..=1 {
                if dx == 0 && dy == 0 {
                    continue;
                }
                let nx = x + dx;
                let ny = y + dy;
                if !self.in_bounds(nx, ny) {
                    continue;
                }
                if self.get(nx, ny).kind == CellKind::Leaf {
                    return true;
                }
            }
        }
        false
    }
}

fn model(app: &App) -> Model {
    let win_w = (GRID_W as f32 * CELL_SIZE).round() as u32;
    let win_h = (GRID_H as f32 * CELL_SIZE).round() as u32;
    app.new_window()
        .size(win_w, win_h)
        .title("day003 - Cellular Automaton (nannou)")
        .event(event)
        .view(view)
        .build()
        .unwrap();

    let mut model = Model {
        grid: Grid::new(GRID_W, GRID_H),
        individuals: HashMap::new(),
        next_id: 1,
        rng: StdRng::seed_from_u64(3),
        view_mode: ViewMode::Normal,
        steps_per_frame: 1,
        tick: 0,
    };

    init_world(&mut model);
    model
}

fn init_world(model: &mut Model) {
    model.grid = Grid::new(GRID_W, GRID_H);
    model.individuals.clear();
    model.next_id = 1;
    model.tick = 0;

    for y in 0..model.grid.h {
        for x in 0..model.grid.w {
            let organic = if model.rng.r#gen::<f32>() < 0.08 {
                model.rng.gen_range(3u8, 11u8)
            } else {
                model.rng.gen_range(0u8, 3u8)
            };
            model.grid.get_mut(x, y).organic = organic.min(ORGANIC_CAP);
        }
    }

    for _ in 0..INITIAL_INDIVIDUALS {
        place_random_seed(model);
    }
}

fn random_gene(rng: &mut StdRng) -> Gene {
    Gene {
        forward_bias: rng.gen_range(GENE_FORWARD_BIAS_MIN, GENE_FORWARD_BIAS_MAX),
        branch_chance: rng.gen_range(GENE_BRANCH_CHANCE_MIN, GENE_BRANCH_CHANCE_MAX),
        germination_turns: rng.gen_range(GENE_GERMINATION_TURNS_MIN, GENE_GERMINATION_TURNS_MAX + 1),
        leaf_chance: rng.gen_range(GENE_LEAF_CHANCE_MIN, GENE_LEAF_CHANCE_MAX),
        flower_chance: rng.gen_range(GENE_FLOWER_CHANCE_MIN, GENE_FLOWER_CHANCE_MAX),
        root_chance: rng.gen_range(GENE_ROOT_CHANCE_MIN, GENE_ROOT_CHANCE_MAX),
    }
}

fn mutate_gene(mut gene: Gene, rng: &mut StdRng) -> Gene {
    let df = rng.gen_range(-GENE_MUTATION_F32_DELTA, GENE_MUTATION_F32_DELTA);
    let db = rng.gen_range(-GENE_MUTATION_F32_DELTA, GENE_MUTATION_F32_DELTA);
    let dl = rng.gen_range(-GENE_MUTATION_F32_DELTA, GENE_MUTATION_F32_DELTA);
    let dfl = rng.gen_range(-GENE_MUTATION_F32_DELTA, GENE_MUTATION_F32_DELTA);
    let dr = rng.gen_range(-GENE_MUTATION_F32_DELTA, GENE_MUTATION_F32_DELTA);
    let dg = rng.gen_range(-GENE_MUTATION_U16_DELTA, GENE_MUTATION_U16_DELTA + 1);

    gene.forward_bias =
        (gene.forward_bias + df).clamp(GENE_FORWARD_BIAS_MIN, GENE_FORWARD_BIAS_MAX);
    gene.branch_chance =
        (gene.branch_chance + db).clamp(GENE_BRANCH_CHANCE_MIN, GENE_BRANCH_CHANCE_MAX);
    gene.leaf_chance = (gene.leaf_chance + dl).clamp(GENE_LEAF_CHANCE_MIN, GENE_LEAF_CHANCE_MAX);
    gene.flower_chance =
        (gene.flower_chance + dfl).clamp(GENE_FLOWER_CHANCE_MIN, GENE_FLOWER_CHANCE_MAX);
    gene.root_chance = (gene.root_chance + dr).clamp(GENE_ROOT_CHANCE_MIN, GENE_ROOT_CHANCE_MAX);

    let g = gene.germination_turns as i32 + dg;
    gene.germination_turns = g
        .clamp(
            GENE_GERMINATION_TURNS_MIN as i32,
            GENE_GERMINATION_TURNS_MAX as i32,
        ) as u16;

    gene
}

fn place_random_seed(model: &mut Model) {
    let id = model.next_id;
    model.next_id += 1;
    let gene = random_gene(&mut model.rng);
    let individual = Individual {
        id,
        gene,
        energy: INITIAL_SEED_ENERGY,
    };
    model.individuals.insert(id, individual);

    for _ in 0..2000 {
        let x = model.rng.gen_range(0, model.grid.w);
        let y = model.rng.gen_range(0, model.grid.h);
        let cell = model.grid.get(x, y);
        if cell.kind != CellKind::Empty {
            continue;
        }
        let organic = cell.organic;
        let c = model.grid.get_mut(x, y);
        c.kind = CellKind::Seed {
            germination_left: gene.germination_turns,
        };
        c.individual_id = Some(id);
        c.organic = organic;
        return;
    }
}

fn event(_app: &App, model: &mut Model, event: WindowEvent) {
    match event {
        WindowEvent::KeyPressed(Key::Space) => {
            model.view_mode = match model.view_mode {
                ViewMode::Normal => ViewMode::Organic,
                ViewMode::Organic => ViewMode::Normal,
            };
        }
        WindowEvent::KeyPressed(Key::Up) => {
            model.steps_per_frame = (model.steps_per_frame + 1).min(32);
        }
        WindowEvent::KeyPressed(Key::Down) => {
            model.steps_per_frame = model.steps_per_frame.saturating_sub(1).max(1);
        }
        WindowEvent::KeyPressed(Key::R) => {
            init_world(model);
        }
        _ => {}
    }
}

fn update(_app: &App, model: &mut Model, _update: Update) {
    for _ in 0..model.steps_per_frame {
        step(model);
        model.tick += 1;
    }
}

fn step(model: &mut Model) {
    prune_disconnected_parts(model);
    apply_toxicity_deaths(model);
    roots_consume_organic(model);
    seeds_consume_organic(model);
    growth_tips_consume_organic(model);
    update_energy_and_handle_death(model);
    seeds_germinate(model);
    growth_step(model);
    flowers_mature(model);
}

fn prune_disconnected_parts(model: &mut Model) {
    let mut by_id: HashMap<u32, Vec<(i32, i32)>> = HashMap::new();
    for y in 0..model.grid.h {
        for x in 0..model.grid.w {
            let cell = model.grid.get(x, y);
            if let Some(id) = cell.individual_id {
                if cell.kind != CellKind::Empty {
                    by_id.entry(id).or_default().push((x, y));
                }
            }
        }
    }

    for (id, positions) in by_id {
        let mut seeds = Vec::new();
        for &(x, y) in &positions {
            if matches!(model.grid.get(x, y).kind, CellKind::Seed { .. }) {
                seeds.push((x, y));
            }
        }
        if seeds.is_empty() {
            continue;
        }

        let mut visited = vec![false; (model.grid.w * model.grid.h) as usize];
        let mut q = VecDeque::new();
        for (sx, sy) in seeds {
            q.push_back((sx, sy));
            visited[model.grid.idx(sx, sy)] = true;
        }

        while let Some((x, y)) = q.pop_front() {
            for (nx, ny, _) in model.grid.neighbors4(x, y) {
                if !model.grid.in_bounds(nx, ny) {
                    continue;
                }
                let ncell = model.grid.get(nx, ny);
                if ncell.individual_id != Some(id) || ncell.kind == CellKind::Empty {
                    continue;
                }
                let ni = model.grid.idx(nx, ny);
                if visited[ni] {
                    continue;
                }
                visited[ni] = true;
                q.push_back((nx, ny));
            }
        }

        for &(x, y) in &positions {
            let i = model.grid.idx(x, y);
            if visited[i] {
                continue;
            }
            let cell = model.grid.get(x, y);
            if matches!(cell.kind, CellKind::Seed { .. }) {
                continue;
            }
            kill_cell_into_organic(&mut model.grid, x, y);
        }
    }
}

fn apply_toxicity_deaths(model: &mut Model) {
    for y in 0..model.grid.h {
        for x in 0..model.grid.w {
            let cell = model.grid.get(x, y);
            if cell.kind == CellKind::Empty {
                continue;
            }
            if cell.organic < 12 {
                continue;
            }
            if matches!(
                cell.kind,
                CellKind::Root
                    | CellKind::Seed { .. }
                    | CellKind::GrowthTip { .. }
                    | CellKind::Branch { .. }
            ) {
                continue;
            }
            kill_cell_into_organic(&mut model.grid, x, y);
        }
    }
}

fn roots_consume_organic(model: &mut Model) {
    let mut roots = Vec::new();
    for y in 0..model.grid.h {
        for x in 0..model.grid.w {
            let cell = model.grid.get(x, y);
            if cell.kind == CellKind::Root {
                if let Some(id) = cell.individual_id {
                    roots.push((x, y, id));
                }
            }
        }
    }

    roots.shuffle(&mut model.rng);
    for (x, y, id) in roots {
        let mut candidates = Vec::new();
        for dy in -2..=2 {
            for dx in -2..=2 {
                let nx = x + dx;
                let ny = y + dy;
                if !model.grid.in_bounds(nx, ny) {
                    continue;
                }
                let organic = model.grid.get(nx, ny).organic;
                if organic > 0 {
                    candidates.push((nx, ny));
                }
            }
        }
        if candidates.is_empty() {
            continue;
        }
        let (tx, ty) = candidates[model.rng.gen_range(0, candidates.len())];
        let tcell = model.grid.get_mut(tx, ty);
        tcell.organic = tcell.organic.saturating_sub(1);
        if let Some(ind) = model.individuals.get_mut(&id) {
            ind.energy = (ind.energy + ROOT_ORGANIC_CONSUME_GAIN).min(ENERGY_CAP);
        }
    }
}

fn seeds_consume_organic(model: &mut Model) {
    let mut seeds = Vec::new();
    for y in 0..model.grid.h {
        for x in 0..model.grid.w {
            let cell = model.grid.get(x, y);
            if matches!(cell.kind, CellKind::Seed { .. }) {
                if let Some(id) = cell.individual_id {
                    seeds.push((x, y, id));
                }
            }
        }
    }

    seeds.shuffle(&mut model.rng);
    for (x, y, id) in seeds {
        let mut candidates = Vec::new();
        for (nx, ny) in model.grid.neighbors9(x, y) {
            if !model.grid.in_bounds(nx, ny) {
                continue;
            }
            let organic = model.grid.get(nx, ny).organic;
            if organic > 0 {
                candidates.push((nx, ny));
            }
        }
        if candidates.is_empty() {
            continue;
        }
        let (tx, ty) = candidates[model.rng.gen_range(0, candidates.len())];
        let tcell = model.grid.get_mut(tx, ty);
        tcell.organic = tcell.organic.saturating_sub(1);
        if let Some(ind) = model.individuals.get_mut(&id) {
            ind.energy = (ind.energy + ROOT_ORGANIC_CONSUME_GAIN).min(ENERGY_CAP);
        }
    }
}

fn growth_tips_consume_organic(model: &mut Model) {
    let mut tips = Vec::new();
    for y in 0..model.grid.h {
        for x in 0..model.grid.w {
            let cell = model.grid.get(x, y);
            if matches!(cell.kind, CellKind::GrowthTip { .. }) {
                if let Some(id) = cell.individual_id {
                    tips.push((x, y, id));
                }
            }
        }
    }

    tips.shuffle(&mut model.rng);
    for (x, y, id) in tips {
        let mut candidates = Vec::new();
        for (nx, ny) in model.grid.neighbors9(x, y) {
            if !model.grid.in_bounds(nx, ny) {
                continue;
            }
            let organic = model.grid.get(nx, ny).organic;
            if organic > 0 {
                candidates.push((nx, ny));
            }
        }
        if candidates.is_empty() {
            continue;
        }
        let (tx, ty) = candidates[model.rng.gen_range(0, candidates.len())];
        let tcell = model.grid.get_mut(tx, ty);
        tcell.organic = tcell.organic.saturating_sub(1);
        if let Some(ind) = model.individuals.get_mut(&id) {
            ind.energy = (ind.energy + GROWTH_TIP_ORGANIC_CONSUME_GAIN).min(ENERGY_CAP);
        }
    }
}

fn update_energy_and_handle_death(model: &mut Model) {
    let mut counts: HashMap<u32, Counts> = HashMap::new();
    for y in 0..model.grid.h {
        for x in 0..model.grid.w {
            let cell = model.grid.get(x, y);
            let Some(id) = cell.individual_id else {
                continue;
            };
            if cell.kind == CellKind::Empty {
                continue;
            }
            let c = counts.entry(id).or_insert_with(Counts::default);
            c.total_cells += 1;
            match cell.kind {
                CellKind::Seed { germination_left } => {
                    c.seed_cells += 1;
                    if germination_left == 0 {
                        c.consumption += SEED_MAINTENANCE_READY;
                    }
                }
                CellKind::Leaf => {
                    c.leaf_cells += 1;
                    let leaf_count = model.grid.leaf_count_in_5x5(x, y);
                    if leaf_count >= 3 {
                        c.production += LEAF_ENERGY_GAIN_CROWDED;
                    } else {
                        c.production += LEAF_ENERGY_GAIN;
                    }
                    c.consumption += CELL_MAINTENANCE;
                }
                CellKind::Root => {
                    c.root_cells += 1;
                    c.consumption += CELL_MAINTENANCE;
                }
                CellKind::GrowthTip { .. } => {
                    c.growth_tip_cells += 1;
                    c.consumption += GROWTH_TIP_MAINTENANCE;
                }
                CellKind::Flower { .. } => {
                    c.flower_cells += 1;
                    c.consumption += FLOWER_MAINTENANCE;
                }
                CellKind::Branch { .. } => {
                    c.branch_cells += 1;
                    c.consumption += CELL_MAINTENANCE;
                }
                CellKind::Empty => {}
            }
        }
    }

    let ids: Vec<u32> = model.individuals.keys().copied().collect();
    for id in ids {
        let c = counts.get(&id).copied().unwrap_or_default();

        let can_pay = model
            .individuals
            .get(&id)
            .is_some_and(|ind| ind.energy + c.production >= c.consumption);
        if !can_pay {
            if let Some(ind) = model.individuals.get_mut(&id) {
                ind.energy = 0;
            }
            kill_all_cells(model, id);
            model.individuals.remove(&id);
            continue;
        }

        if let Some(ind) = model.individuals.get_mut(&id) {
            ind.energy = (ind.energy + c.production - c.consumption).clamp(0, ENERGY_CAP);
        }

        if c.growth_tip_cells == 0 && (c.total_cells - c.seed_cells) > 0 {
            kill_all_non_seed_cells(model, id);
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Counts {
    total_cells: i32,
    seed_cells: i32,
    branch_cells: i32,
    growth_tip_cells: i32,
    leaf_cells: i32,
    root_cells: i32,
    flower_cells: i32,
    production: i32,
    consumption: i32,
}

fn kill_all_non_seed_cells(model: &mut Model, id: u32) {
    for y in 0..model.grid.h {
        for x in 0..model.grid.w {
            let cell = model.grid.get(x, y);
            if cell.individual_id != Some(id) {
                continue;
            }
            if matches!(cell.kind, CellKind::Seed { .. }) {
                continue;
            }
            if cell.kind == CellKind::Empty {
                continue;
            }
            kill_cell_into_organic(&mut model.grid, x, y);
        }
    }
}

fn kill_all_cells(model: &mut Model, id: u32) {
    for y in 0..model.grid.h {
        for x in 0..model.grid.w {
            let cell = model.grid.get(x, y);
            if cell.individual_id != Some(id) {
                continue;
            }
            if cell.kind == CellKind::Empty {
                continue;
            }
            kill_cell_into_organic(&mut model.grid, x, y);
        }
    }
}

fn kill_individual(model: &mut Model, id: u32) {
    kill_all_cells(model, id);
    model.individuals.remove(&id);
}

fn kill_cell_into_organic(grid: &mut Grid, x: i32, y: i32) {
    let center = grid.get(x, y);
    let organic_center = center
        .organic
        .saturating_add(DEATH_ORGANIC_CENTER_BOOST)
        .min(ORGANIC_CAP);
    let id = center.individual_id;

    {
        let c = grid.get_mut(x, y);
        c.kind = CellKind::Empty;
        c.individual_id = None;
        c.organic = organic_center;
    }

    for (nx, ny) in grid.neighbors9(x, y) {
        if !grid.in_bounds(nx, ny) {
            continue;
        }
        if nx == x && ny == y {
            continue;
        }
        let ncell = grid.get(nx, ny);
        if ncell.kind != CellKind::Empty && ncell.individual_id == id {
            continue;
        }
        let c = grid.get_mut(nx, ny);
        c.organic = c
            .organic
            .saturating_add(DEATH_ORGANIC_NEIGHBOR_BOOST)
            .min(ORGANIC_CAP);
    }
}

fn seeds_germinate(model: &mut Model) {
    let mut seeds = Vec::new();
    for y in 0..model.grid.h {
        for x in 0..model.grid.w {
            let cell = model.grid.get(x, y);
            if let (CellKind::Seed { germination_left }, Some(id)) = (cell.kind, cell.individual_id)
            {
                seeds.push((x, y, id, germination_left));
            }
        }
    }

    seeds.shuffle(&mut model.rng);
    for (x, y, id, left) in seeds {
        if !model.individuals.contains_key(&id) {
            continue;
        }
        if left > 0 {
            if let CellKind::Seed { germination_left } = &mut model.grid.get_mut(x, y).kind {
                *germination_left = germination_left.saturating_sub(1);
            }
            continue;
        }
        let mut empties = Vec::new();
        for (nx, ny, dir) in model.grid.neighbors4(x, y) {
            if !model.grid.in_bounds(nx, ny) {
                continue;
            }
            let c = model.grid.get(nx, ny);
            if c.kind == CellKind::Empty && c.organic < 12 {
                empties.push((nx, ny, dir));
            }
        }
        if empties.is_empty() {
            continue;
        }

        let energy_now = model.individuals.get(&id).map(|ind| ind.energy).unwrap_or(0);
        if energy_now < BUILD_COST {
            kill_individual(model, id);
            continue;
        }

        let (tx, ty, dir) = empties[model.rng.gen_range(0, empties.len())];
        let organic = model.grid.get(tx, ty).organic;
        let t = model.grid.get_mut(tx, ty);
        t.kind = CellKind::GrowthTip { dir };
        t.individual_id = Some(id);
        t.organic = organic;
        if let Some(ind) = model.individuals.get_mut(&id) {
            ind.energy -= BUILD_COST;
        }
    }
}

fn growth_step(model: &mut Model) {
    let mut tips = Vec::new();
    for y in 0..model.grid.h {
        for x in 0..model.grid.w {
            let cell = model.grid.get(x, y);
            if let (CellKind::GrowthTip { dir }, Some(id)) = (cell.kind, cell.individual_id) {
                tips.push((x, y, id, dir));
            }
        }
    }

    tips.shuffle(&mut model.rng);
    for (x, y, id, dir) in tips {
        let Some(ind) = model.individuals.get(&id).cloned() else {
            continue;
        };
        if model.grid.get(x, y).kind != (CellKind::GrowthTip { dir }) {
            continue;
        }

        let mut growth_targets = Vec::new();
        for cand_dir in pick_dirs_biased(&mut model.rng, dir, ind.gene.forward_bias) {
            let (dx, dy) = cand_dir.delta();
            let nx = x + dx;
            let ny = y + dy;
            if !model.grid.in_bounds(nx, ny) {
                continue;
            }
            let c = model.grid.get(nx, ny);
            if c.kind == CellKind::Empty && c.organic < 12 {
                growth_targets.push((nx, ny, cand_dir));
            }
        }

        if growth_targets.is_empty() {
            let old_cell_organic = model.grid.get(x, y).organic;
            let cell = model.grid.get_mut(x, y);
            cell.kind = CellKind::Branch { conn: 0 };
            cell.individual_id = Some(id);
            cell.organic = old_cell_organic;
            continue;
        }

        let mut desired = Vec::new();
        desired.push(growth_targets[0]);
        if model.rng.r#gen::<f32>() < ind.gene.branch_chance && growth_targets.len() >= 2 {
            desired.push(growth_targets[1]);
        }

        let need_energy = desired.len() as i32 * BUILD_COST;
        let energy_now = model.individuals.get(&id).map(|ind| ind.energy).unwrap_or(0);
        if energy_now < need_energy {
            kill_individual(model, id);
            continue;
        }

        let mut conn: u8 = 0;
        for &(_, _, d) in &desired {
            conn |= dir_bit(d);
        }
        let old_cell_organic = model.grid.get(x, y).organic;
        {
            let cell = model.grid.get_mut(x, y);
            cell.kind = CellKind::Branch { conn };
            cell.individual_id = Some(id);
            cell.organic = old_cell_organic;
        }

        for (nx, ny, ndir) in desired {
            let organic = model.grid.get(nx, ny).organic;
            let ncell = model.grid.get_mut(nx, ny);
            ncell.kind = CellKind::GrowthTip { dir: ndir };
            ncell.individual_id = Some(id);
            ncell.organic = organic;
        }
        if let Some(ind_mut) = model.individuals.get_mut(&id) {
            ind_mut.energy -= need_energy;
        }

        lateral_spawn(model, id, x, y);
    }
}

fn lateral_spawn(model: &mut Model, id: u32, x: i32, y: i32) {
    let Some(ind) = model.individuals.get(&id).cloned() else {
        return;
    };

    let mut attempts = Vec::new();
    for (nx, ny, dir) in model.grid.neighbors4(x, y) {
        if !model.grid.in_bounds(nx, ny) {
            continue;
        }
        let c = model.grid.get(nx, ny);
        if c.kind != CellKind::Empty || c.organic >= 12 {
            continue;
        }
        attempts.push((nx, ny, dir));
    }

    if attempts.is_empty() {
        return;
    }

    let roll = model.rng.r#gen::<f32>();
    let (kind, cost) = if roll < ind.gene.leaf_chance {
        (Some(CellKind::Leaf), BUILD_COST)
    } else if roll < ind.gene.leaf_chance + ind.gene.root_chance {
        (Some(CellKind::Root), BUILD_COST)
    } else if roll < ind.gene.leaf_chance + ind.gene.root_chance + ind.gene.flower_chance {
        let dir = attempts[model.rng.gen_range(0, attempts.len())].2;
        (Some(CellKind::Flower { age: 0, launch_dir: dir }), BUILD_COST)
    } else {
        (None, 0)
    };

    let Some(kind) = kind else {
        return;
    };

    let energy_now = model.individuals.get(&id).map(|ind| ind.energy).unwrap_or(0);
    if energy_now < cost {
        kill_individual(model, id);
        return;
    }

    attempts.shuffle(&mut model.rng);
    for (nx, ny, dir) in attempts {
        if kind == CellKind::Leaf && model.grid.has_leaf_in_radius1(nx, ny) {
            continue;
        }
        let organic = model.grid.get(nx, ny).organic;
        let cell = model.grid.get_mut(nx, ny);
        cell.kind = match kind {
            CellKind::Flower { .. } => CellKind::Flower { age: 0, launch_dir: dir },
            other => other,
        };
        cell.individual_id = Some(id);
        cell.organic = organic;
        if let Some(ind_mut) = model.individuals.get_mut(&id) {
            ind_mut.energy -= cost;
        }
        return;
    }
}

fn pick_dirs_biased(rng: &mut StdRng, dir: Dir, forward_bias: f32) -> Vec<Dir> {
    let forward = dir;
    let mut others = Dir::all().into_iter().filter(|d| *d != forward).collect::<Vec<_>>();
    others.shuffle(rng);

    let mut order = Vec::new();
    if rng.r#gen::<f32>() < forward_bias {
        order.push(forward);
        order.extend(others);
    } else {
        order.extend(others);
        order.push(forward);
    }
    order
}

fn dir_bit(dir: Dir) -> u8 {
    match dir {
        Dir::Up => 1,
        Dir::Right => 2,
        Dir::Down => 4,
        Dir::Left => 8,
    }
}

fn flowers_mature(model: &mut Model) {
    let mut flowers = Vec::new();
    for y in 0..model.grid.h {
        for x in 0..model.grid.w {
            let cell = model.grid.get(x, y);
            if let (CellKind::Flower { age, launch_dir }, Some(id)) = (cell.kind, cell.individual_id)
            {
                flowers.push((x, y, id, age, launch_dir));
            }
        }
    }

    flowers.shuffle(&mut model.rng);
    for (x, y, id, age, launch_dir) in flowers {
        let cell = model.grid.get(x, y);
        if cell.kind != (CellKind::Flower { age, launch_dir }) || cell.individual_id != Some(id) {
            continue;
        }

        if age < 3 {
            if let CellKind::Flower { age: a, .. } = &mut model.grid.get_mut(x, y).kind {
                *a = a.saturating_add(1);
            }
            continue;
        }

        let (dx, dy) = launch_dir.delta();
        let mut lx = x;
        let mut ly = y;
        for _ in 0..5 {
            let nx = lx + dx;
            let ny = ly + dy;
            if !model.grid.in_bounds(nx, ny) {
                break;
            }
            if model.grid.get(nx, ny).kind != CellKind::Empty {
                break;
            }
            lx = nx;
            ly = ny;
        }

        kill_cell_into_organic(&mut model.grid, x, y);
        spawn_offspring_seed(model, lx, ly, id);
    }
}

fn spawn_offspring_seed(model: &mut Model, x: i32, y: i32, parent_id: u32) {
    if !model.grid.in_bounds(x, y) {
        return;
    }
    if model.grid.get(x, y).kind != CellKind::Empty {
        return;
    }
    let Some(parent) = model.individuals.get(&parent_id).cloned() else {
        return;
    };

    let id = model.next_id;
    model.next_id += 1;
    let gene = mutate_gene(parent.gene, &mut model.rng);
    model.individuals.insert(
        id,
        Individual {
            id,
            gene,
            energy: INITIAL_SEED_ENERGY,
        },
    );

    let organic = model.grid.get(x, y).organic;
    let c = model.grid.get_mut(x, y);
    c.kind = CellKind::Seed {
        germination_left: gene.germination_turns,
    };
    c.individual_id = Some(id);
    c.organic = organic;
}

fn view(app: &App, model: &Model, frame: Frame) {
    let draw = app.draw();
    draw.background().color(BLACK);

    for y in 0..model.grid.h {
        for x in 0..model.grid.w {
            let cell = model.grid.get(x, y);
            let p = grid_to_world(x, y, model.grid.w, model.grid.h);
            let color = match model.view_mode {
                ViewMode::Normal => color_for_cell(cell),
                ViewMode::Organic => color_for_organic(cell.organic),
            };
            draw.rect()
                .x_y(p.x, p.y)
                .w_h(CELL_SIZE, CELL_SIZE)
                .color(color);
        }
    }

    let mouse = app.mouse.position();
    if let Some((gx, gy)) = world_to_grid(mouse, model.grid.w, model.grid.h) {
        if model.grid.in_bounds(gx, gy) {
            let cell = model.grid.get(gx, gy);
            let text = hover_text(model, gx, gy, cell);
            draw.text(&text)
                .x_y(0.0, (model.grid.h as f32 * CELL_SIZE) * 0.45)
                .font_size(14)
                .color(WHITE);
        }
    }

    draw.to_frame(app, &frame).unwrap();
}

fn hover_text(model: &Model, x: i32, y: i32, cell: Cell) -> String {
    let kind = match cell.kind {
        CellKind::Empty => "Empty",
        CellKind::Root => "Root",
        CellKind::Branch { .. } => "Branch",
        CellKind::GrowthTip { .. } => "GrowthTip",
        CellKind::Leaf => "Leaf",
        CellKind::Flower { .. } => "Flower",
        CellKind::Seed { .. } => "Seed",
    };
    let mut s = format!(
        "tick={}  pos=({}, {})  kind={}  organic={}",
        model.tick, x, y, kind, cell.organic
    );

    if let Some(id) = cell.individual_id {
        if let Some(ind) = model.individuals.get(&id) {
            s.push_str(&format!(
                "  id={}  energy={}  gene=[forward_bias:{:.2} branch:{:.2} germ:{} leaf:{:.2} flower:{:.2} root:{:.2}]",
                id,
                ind.energy,
                ind.gene.forward_bias,
                ind.gene.branch_chance,
                ind.gene.germination_turns,
                ind.gene.leaf_chance,
                ind.gene.flower_chance,
                ind.gene.root_chance
            ));
        }
    }

    s.push_str("  (Space:mode / Up-Down:speed / R:reset)");
    s
}

fn grid_to_world(x: i32, y: i32, w: i32, h: i32) -> Point2 {
    let ox = -((w as f32) * CELL_SIZE) / 2.0 + CELL_SIZE / 2.0;
    let oy = -((h as f32) * CELL_SIZE) / 2.0 + CELL_SIZE / 2.0;
    pt2(ox + x as f32 * CELL_SIZE, oy + y as f32 * CELL_SIZE)
}

fn world_to_grid(p: Point2, w: i32, h: i32) -> Option<(i32, i32)> {
    let ox = -((w as f32) * CELL_SIZE) / 2.0;
    let oy = -((h as f32) * CELL_SIZE) / 2.0;
    let gx = ((p.x - ox) / CELL_SIZE).floor() as i32;
    let gy = ((p.y - oy) / CELL_SIZE).floor() as i32;
    Some((gx, gy))
}

fn color_for_cell(cell: Cell) -> Srgba {
    match cell.kind {
        CellKind::Empty => rgba(0.02, 0.02, 0.02, 1.0),
        CellKind::Branch { .. } => rgba(0.45, 0.25, 0.10, 1.0),
        CellKind::GrowthTip { .. } => rgba(0.85, 0.55, 0.20, 1.0),
        CellKind::Leaf => rgba(0.15, 0.85, 0.25, 1.0),
        CellKind::Root => rgba(0.55, 0.35, 0.15, 1.0),
        CellKind::Flower { .. } => rgba(0.95, 0.25, 0.75, 1.0),
        CellKind::Seed { .. } => rgba(0.90, 0.80, 0.20, 1.0),
    }
}

fn color_for_organic(organic: u8) -> Srgba {
    let t = (organic as f32 / 15.0).clamp(0.0, 1.0);
    let (lr, lg, lb) = (0.05, 0.10, 0.20);
    let (hr, hg, hb) = (0.85, 0.15, 0.15);
    rgba(
        lr + (hr - lr) * t,
        lg + (hg - lg) * t,
        lb + (hb - lb) * t,
        1.0,
    )
}
