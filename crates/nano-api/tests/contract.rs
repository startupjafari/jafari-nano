//! OpenAPI contract: the router's route table and `docs/api/openapi.json` describe the
//! same set of (method, path) pairs, in both directions; every `$ref` resolves and every
//! operation has a unique `operationId`.

use std::collections::BTreeSet;

fn spec() -> serde_json::Value {
    serde_json::from_str(nano_api::routes::health::OPENAPI_JSON).expect("docs/api/openapi.json is valid JSON")
}

fn spec_ops(spec: &serde_json::Value) -> BTreeSet<(String, String)> {
    let mut out = BTreeSet::new();
    for (path, item) in spec["paths"].as_object().expect("paths object") {
        for (method, _) in item.as_object().expect("path item") {
            if matches!(method.as_str(), "get" | "post" | "put" | "patch" | "delete" | "head" | "options") {
                out.insert((method.to_uppercase(), path.clone()));
            }
        }
    }
    out
}

#[test]
fn router_and_spec_match() {
    let spec = spec();
    assert_eq!(spec["openapi"], "3.1.0");
    let documented = spec_ops(&spec);
    let routed: BTreeSet<(String, String)> =
        nano_api::all_routes().into_iter().map(|(m, p)| (m.to_string(), p.to_string())).collect();
    let undocumented: Vec<_> = routed.difference(&documented).collect();
    let phantom: Vec<_> = documented.difference(&routed).collect();
    assert!(undocumented.is_empty(), "routes missing from openapi.json: {undocumented:?}");
    assert!(phantom.is_empty(), "openapi.json documents routes the router does not have: {phantom:?}");
}

fn resolve<'a>(root: &'a serde_json::Value, r: &str) -> Option<&'a serde_json::Value> {
    let mut cur = root;
    for part in r.strip_prefix("#/")?.split('/') {
        cur = cur.get(part)?;
    }
    Some(cur)
}

fn walk_refs(root: &serde_json::Value, v: &serde_json::Value, bad: &mut Vec<String>) {
    match v {
        serde_json::Value::Object(m) => {
            for (k, x) in m {
                if k == "$ref" {
                    let r = x.as_str().unwrap_or_default();
                    if resolve(root, r).is_none() {
                        bad.push(r.to_string());
                    }
                } else {
                    walk_refs(root, x, bad);
                }
            }
        }
        serde_json::Value::Array(a) => a.iter().for_each(|x| walk_refs(root, x, bad)),
        _ => {}
    }
}

#[test]
fn refs_resolve_and_operation_ids_unique() {
    let spec = spec();
    let mut bad = Vec::new();
    walk_refs(&spec, &spec, &mut bad);
    assert!(bad.is_empty(), "unresolved $ref: {bad:?}");
    let mut ids = BTreeSet::new();
    for (path, item) in spec["paths"].as_object().unwrap() {
        for (method, op) in item.as_object().unwrap() {
            let id = op["operationId"].as_str().unwrap_or_else(|| panic!("{method} {path} has no operationId"));
            assert!(ids.insert(id.to_string()), "duplicate operationId {id}");
            assert!(op["responses"].as_object().is_some_and(|r| !r.is_empty()), "{method} {path} has no responses");
        }
    }
}

#[test]
fn path_parameters_are_declared() {
    let spec = spec();
    for (path, item) in spec["paths"].as_object().unwrap() {
        let wanted: Vec<&str> =
            path.split('/').filter_map(|s| s.strip_prefix('{').and_then(|s| s.strip_suffix('}'))).collect();
        for (method, op) in item.as_object().unwrap() {
            for w in &wanted {
                let declared = op["parameters"]
                    .as_array()
                    .is_some_and(|ps| ps.iter().any(|p| p["in"] == "path" && p["name"] == *w && p["required"] == true));
                assert!(declared, "{method} {path}: path parameter `{w}` not declared");
            }
        }
    }
}
