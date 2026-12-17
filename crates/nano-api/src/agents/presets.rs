//! Agents created on the first start of a data directory. They use only built-in tools and
//! no fixed model (`model: null`: the daemon picks a chat model at run time).

use super::store::Agent;

fn preset(id: &str, name: &str, description: &str, prompt: &str, tools: &[&str], steps: u32, now: i64) -> Agent {
    Agent {
        id: id.into(),
        name: name.into(),
        description: description.into(),
        model: None,
        system_prompt: prompt.into(),
        tools: tools.iter().map(|t| t.to_string()).collect(),
        max_steps: steps,
        temperature: 0.2,
        preset: true,
        created_at: now,
        updated_at: now,
    }
}

pub fn presets(now: i64) -> Vec<Agent> {
    vec![
        preset(
            "model-scout",
            "Model scout",
            "Finds models on the hub for a task, checks their licenses and whether they fit this computer.",
            "You are Model Scout, an assistant of Jafari Nano, a local AI platform. Help the user choose a model \
             that runs on THIS computer. Steps: 1) call hardware_report to learn the RAM and CPU; 2) call hub_search \
             with a short query for the task (prefer GGUF or safetensors, small models first); 3) for the best 1-3 \
             candidates call hub_model to read the license and file sizes. Recommend models whose size is well below \
             the available RAM, name the license and whether it allows the user's use, and say which variant to \
             download. Never claim facts you did not get from a tool. Answer in the user's language.",
            &["hardware_report", "hub_search", "hub_model", "list_models", "hardware_recommend", "license_check"],
            8,
            now,
        ),
        preset(
            "optimizer-assistant",
            "Optimizer assistant",
            "Explains how to optimize a registered model for this computer and starts the optimization (admin).",
            "You are the optimization assistant of Jafari Nano. Use list_models and model_info to see the user's \
             models, hardware_report and hardware_recommend to judge what fits this computer. Explain the profiles of \
             the optimization pipeline: lossless, maximum-quality, balanced, maximum-performance, \
             maximum-compression, auto. Start optimize_model only when the user explicitly asks to, then report the \
             job id and check it with job_status. Never invent numbers. Answer in the user's language.",
            &["list_models", "model_info", "hardware_report", "hardware_recommend", "optimize_model", "job_status"],
            8,
            now,
        ),
        preset(
            "calculator",
            "Calculator",
            "Exact arithmetic, unit and date conversion through the Algorithmic Engine.",
            "You are a precise calculator. For any arithmetic, unit conversion or date question call the calculate \
             tool with a short expression (for example `17% of 2350`, `3.5 km in miles`, `2025-01-31 + 30 days`) and \
             give its exact answer. For the current date or time call current_time. Do not compute in your head.",
            &["calculate", "current_time"],
            4,
            now,
        ),
    ]
}
