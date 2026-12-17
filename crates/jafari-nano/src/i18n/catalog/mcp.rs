//! `mcp`: the stdio MCP bridge (diagnostics on stderr; stdout carries only the protocol).

crate::messages! {
    NO_DAEMON {
        en: "the Jafari Nano daemon is not running. Start `jafari-nano serve` first (or set JAFARI_NANO_URL)",
        ru: "демон Jafari Nano не запущен. Сначала запустите `jafari-nano serve` (или задайте JAFARI_NANO_URL)",
        kk: "Jafari Nano демоны іске қосылмаған. Алдымен `jafari-nano serve` іске қосыңыз (немесе JAFARI_NANO_URL орнатыңыз)",
    }
    NO_DAEMON_DETAIL {
        en: "the Jafari Nano daemon is not reachable ({error}). Start `jafari-nano serve` first (or set JAFARI_NANO_URL)",
        ru: "демон Jafari Nano недоступен ({error}). Сначала запустите `jafari-nano serve` (или задайте JAFARI_NANO_URL)",
        kk: "Jafari Nano демонына қол жетпейді ({error}). Алдымен `jafari-nano serve` іске қосыңыз (немесе JAFARI_NANO_URL орнатыңыз)",
    }
    SERVING {
        en: "MCP over stdio, daemon {address}",
        ru: "MCP работает через stdio, демон {address}",
        kk: "MCP stdio арқылы жұмыс істейді, демон {address}",
    }
    ENDED { en: "MCP session ended", ru: "сеанс MCP завершён", kk: "MCP сеансы аяқталды" }
}
