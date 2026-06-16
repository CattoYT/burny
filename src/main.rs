#![recursion_limit = "256"]

mod data;
mod gui;
mod model;
mod training;

fn main() {
    println!("Hello, world!");

    gui::spawn_gui();
}
