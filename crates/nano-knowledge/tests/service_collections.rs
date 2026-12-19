//! Service collections (`_chat`: chat attachments): hidden from searches without a named
//! collection, search restricted to documents, opening fragments, TTL purge and `touch`.

mod common;

use common::*;
use nano_core::TenantId;
use nano_knowledge::store::{CHAT_COLLECTION, is_service_collection};
use nano_knowledge::{AddRequest, AddStatus, KnowledgeStore, SearchMode, SearchOptions};

fn add(store: &KnowledgeStore, t: &TenantId, coll: &str, name: &str, text: &str) -> String {
    store
        .add_bytes(&AddRequest {
            tenant: t,
            collection: coll,
            source: name,
            bytes: text.as_bytes(),
            replace_same_source: false,
        })
        .unwrap()
        .document
        .id
}

fn opts(mode: SearchMode) -> SearchOptions {
    SearchOptions { k: 5, mode, ..SearchOptions::default() }
}

#[test]
fn service_collections_are_searched_only_when_named() {
    assert!(is_service_collection(CHAT_COLLECTION) && !is_service_collection("default"));
    let store = store();
    let t = TenantId::local();
    add(&store, &t, "default", "kb.txt", "Склад номер семь открыт с девяти утра.");
    let att = add(&store, &t, CHAT_COLLECTION, "chat.txt", "Пароль от склада номер семь: бирюзовый жираф.");
    for mode in [SearchMode::Bm25, SearchMode::Dense, SearchMode::Hybrid] {
        let r = store.search(&t, "склад номер семь", &opts(mode)).unwrap();
        assert!(!r.hits.is_empty(), "{mode:?}");
        assert!(r.hits.iter().all(|h| h.collection == "default"), "{mode:?}: an attachment leaked into a KB search");
        let named = store.search(
            &t,
            "склад номер семь",
            &SearchOptions { collections: vec![CHAT_COLLECTION.into()], ..opts(mode) },
        );
        assert!(named.unwrap().hits.iter().all(|h| h.document_id == att), "{mode:?}");
    }
}

#[test]
fn search_can_be_restricted_to_documents() {
    let store = store();
    let t = TenantId::local();
    let filler: String = (0..40).map(|i| format!("Абзац {i} о логистике и поставках на склад.\n\n")).collect();
    let a = add(
        &store,
        &t,
        CHAT_COLLECTION,
        "a.txt",
        &format!("{filler}Поставка бананов ожидается в четверг.\n\n{filler}"),
    );
    let b = add(&store, &t, CHAT_COLLECTION, "b.txt", "Поставка бананов отменена, бананы закончились.");
    for mode in [SearchMode::Bm25, SearchMode::Dense, SearchMode::Hybrid] {
        let only_a = SearchOptions { documents: vec![a.clone()], ..opts(mode) };
        let r = store.search(&t, "поставка бананов", &only_a).unwrap();
        assert!(!r.hits.is_empty(), "{mode:?}");
        assert!(r.hits.iter().all(|h| h.document_id == a), "{mode:?}");
        if mode != SearchMode::Dense {
            assert!(r.hits[0].text.contains("бананов ожидается"), "{mode:?}: {}", r.hits[0].text);
        }
        let both = SearchOptions { documents: vec![a.clone(), b.clone()], ..opts(mode) };
        let ids: Vec<String> =
            store.search(&t, "поставка бананов", &both).unwrap().hits.into_iter().map(|h| h.document_id).collect();
        assert!(ids.contains(&b), "{mode:?}");
    }
    // Another tenant's id or an unknown id restricts to nothing.
    let other = TenantId::new("other");
    let r = store.search(&other, "поставка", &SearchOptions { documents: vec![a.clone()], ..opts(SearchMode::Hybrid) });
    assert!(r.unwrap().hits.is_empty());
    let r = store.search(
        &t,
        "поставка",
        &SearchOptions { documents: vec!["doc_missing".into()], ..opts(SearchMode::Bm25) },
    );
    assert!(r.unwrap().hits.is_empty());

    let lead = store.leading_hits(&t, std::slice::from_ref(&a), 3).unwrap();
    assert_eq!(lead.len(), 3);
    assert_eq!(lead.iter().map(|h| h.ord).collect::<Vec<_>>(), vec![0, 1, 2]);
    assert_eq!(lead[0].start, 0);
    assert!(store.leading_hits(&other, std::slice::from_ref(&a), 3).unwrap().is_empty(), "tenant-scoped");
}

#[test]
fn purge_deletes_old_service_documents_of_every_tenant_only() {
    let store = store();
    let (t1, t2) = (TenantId::local(), TenantId::new("t2"));
    let a = add(&store, &t1, CHAT_COLLECTION, "a.txt", "первый файл");
    add(&store, &t2, CHAT_COLLECTION, "b.txt", "второй файл");
    let kb = add(&store, &t1, "default", "kb.txt", "база знаний");
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs() as i64;
    assert_eq!(store.purge_older_than(CHAT_COLLECTION, now - 60).unwrap(), 0, "fresh documents stay");
    // A duplicate upload touches the existing document.
    let dup = store
        .add_bytes(&AddRequest {
            tenant: &t1,
            collection: CHAT_COLLECTION,
            source: "again.txt",
            bytes: "первый файл".as_bytes(),
            replace_same_source: false,
        })
        .unwrap();
    assert_eq!((dup.status, dup.document.id.clone()), (AddStatus::Duplicate, a.clone()));
    assert!(store.touch(&t1, &a).unwrap() >= now);
    assert!(store.touch(&t2, &a).is_err(), "touch is tenant-scoped");
    assert_eq!(store.purge_older_than(CHAT_COLLECTION, now + 3600).unwrap(), 2);
    assert!(store.get(&t1, &a).is_err());
    assert!(store.get(&t1, &kb).is_ok(), "other collections are untouched");
    assert_eq!(store.stats(Some(&t2)).unwrap().documents, 0);
}
