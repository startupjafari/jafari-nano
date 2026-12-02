//! PDF parsing worker: see `nano_knowledge::extract::pdf`. Not meant to be run by hand.

fn main() {
    std::process::exit(nano_knowledge::pdf_worker_main());
}
