with open('.agents/skills/rudy-lang/SKILL.md', 'a', encoding='utf-8') as f:
    f.write('\n## Rust-Like Fearless Error Handling (v7.254.0+)\n')
    f.write('Rudy incorporates native C-core Result and Option primitives to handle errors and absences safely, avoiding the null-pointer paradigm. Functions include Ok(val), Err(msg), Some(val), unwrap(obj), unwrap_or(obj, fallback), unwrap_or_else(obj, lambda_fn), and panic(msg).\n')
