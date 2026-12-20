//! Server reason codes → messages (TD-052): license verdict reasons, fusion issues and
//! suggestions, model compatibility and device notes, hardware fit reasons, download errors,
//! image input errors.
//!
//! Keys are the server's `code`; placeholders are its `params`. Conventions (shared with
//! Desktop `desktop/src/api/reasons/describe.ts`): `<code>.no_<param>` is the variant used
//! when the optional `param` is absent; `@<param>.<value>` translates a value of a closed set
//! (license operation, storage kind, rate source). English equals the server's text.
//!
//! The entries mirror `desktop/src/api/reasons/messages.ts` (one source of translations for
//! both clients); `tests::english_matches_the_server_catalogs` checks the English side against
//! the server's template catalogs.

use crate::i18n::Msg;

/// Every reason message, keyed by code (`Msg::id`).
pub static ALL: &[Msg] = &[
    // license
    Msg {
        id: "identify.low_confidence",
        en: "The license was identified as {license} with low confidence; check the license file.",
        ru: "Лицензия определена как {license} с низкой уверенностью; проверьте файл лицензии.",
        kk: "Лицензия {license} ретінде төмен сенімділікпен анықталды; лицензия файлын тексеріңіз.",
    },
    Msg {
        id: "identify.ambiguous",
        en: "License signals disagree ({licenses}); the most restrictive terms are shown. Check which license applies.",
        ru: "Признаки лицензии противоречат друг другу ({licenses}); показаны самые строгие условия. Проверьте, какая лицензия действует.",
        kk: "Лицензия белгілері бір-біріне қайшы ({licenses}); ең қатаң шарттар көрсетілген. Қай лицензия қолданылатынын тексеріңіз.",
    },
    Msg {
        id: "identify.unknown",
        en: "Unrecognized license \"{raw}\": its terms are unknown; read it before {op}.",
        ru: "Нераспознанная лицензия «{raw}»: её условия неизвестны; прочитайте её перед операцией «{op}».",
        kk: "Танылмаған лицензия «{raw}»: оның шарттары белгісіз; «{op}» алдында оны оқып шығыңыз.",
    },
    Msg {
        id: "identify.unknown.no_raw",
        en: "The license is missing or unknown; its terms are unknown; check before {op}.",
        ru: "Лицензия отсутствует или неизвестна; её условия неизвестны; проверьте их перед операцией «{op}».",
        kk: "Лицензия жоқ немесе белгісіз; оның шарттары белгісіз; «{op}» алдында тексеріңіз.",
    },
    Msg {
        id: "license.agreement",
        en: "{license} is an agreement with use restrictions; using the model means accepting it.",
        ru: "{license} — соглашение с ограничениями использования; используя модель, вы его принимаете.",
        kk: "{license} — пайдалану шектеулері бар келісім; модельді пайдалану оны қабылдауды білдіреді.",
    },
    Msg {
        id: "combination.non_commercial_input",
        en: "Input \"{input}\" is under {license} (non-commercial only); the combined result cannot be used commercially.",
        ru: "Входная модель «{input}» под лицензией {license} (только некоммерческое использование); результат нельзя использовать коммерчески.",
        kk: "«{input}» кіріс моделі {license} лицензиясымен (тек коммерциялық емес пайдалану); біріктірілген нәтижені коммерциялық мақсатта пайдалануға болмайды.",
    },
    Msg {
        id: "combination.no_improving_other_llms",
        en: "{license} (input \"{input}\") forbids using it to improve any other large language model; confirm that \"{other}\" is the same model family or a derivative of it.",
        ru: "{license} (входная модель «{input}») запрещает использовать её для улучшения других больших языковых моделей; подтвердите, что «{other}» — из того же семейства или её производная.",
        kk: "{license} («{input}» кіріс моделі) оны басқа үлкен тілдік модельдерді жақсартуға пайдалануға тыйым салады; «{other}» сол модельдер тобынан немесе оның туындысы екенін растаңыз.",
    },
    Msg {
        id: "combination.share_alike_unknown_input",
        en: "{license} requires the derived model to be shared under {license} only; the license of input \"{input}\" is unknown, so compatibility cannot be checked.",
        ru: "{license} требует распространять производную модель только под {license}; лицензия входной модели «{input}» неизвестна, поэтому совместимость проверить нельзя.",
        kk: "{license} туынды модельді тек {license} лицензиясымен таратуды талап етеді; «{input}» кіріс моделінің лицензиясы белгісіз, сондықтан үйлесімділікті тексеру мүмкін емес.",
    },
    Msg {
        id: "combination.share_alike_incompatible",
        en: "{license} requires the derived model to be shared under {license} without additional restrictions, but input \"{input}\" is under {input_license}, whose terms cannot be dropped.",
        ru: "{license} требует распространять производную модель под {license} без дополнительных ограничений, но входная модель «{input}» под лицензией {input_license}, от условий которой нельзя отказаться.",
        kk: "{license} туынды модельді қосымша шектеулерсіз {license} лицензиясымен таратуды талап етеді, бірақ «{input}» кіріс моделі {input_license} лицензиясымен, оның шарттарынан бас тартуға болмайды.",
    },
    Msg {
        id: "combination.share_alike_conflict",
        en: "Share-alike licenses {licenses} each require the derived model to be shared under themselves; both cannot hold.",
        ru: "Лицензии share-alike {licenses} требуют распространять производную модель каждая под собой; выполнить это одновременно невозможно.",
        kk: "{licenses} share-alike лицензияларының әрқайсысы туынды модельді өз шарттарымен таратуды талап етеді; екеуін бірдей орындау мүмкін емес.",
    },
    Msg {
        id: "combination.name_prefix_conflict",
        en: "The derived model's name would have to begin with both \"{first}\" and \"{second}\".",
        ru: "Имя производной модели должно было бы начинаться одновременно с «{first}» и «{second}».",
        kk: "Туынды модельдің атауы бір мезгілде «{first}» және «{second}» деп басталуы керек болар еді.",
    },
    Msg {
        id: "notice.name_prefix",
        en: "The model name \"{name}\" must begin with \"{prefix}\".",
        ru: "Имя модели «{name}» должно начинаться с «{prefix}».",
        kk: "«{name}» модель атауы «{prefix}» деп басталуы керек.",
    },
    Msg {
        id: "matrix.missing_row",
        en: "No terms encoded for this license.",
        ru: "Для этой лицензии условия не заданы.",
        kk: "Бұл лицензия үшін шарттар енгізілмеген.",
    },
    Msg {
        id: "bsd.variant_unknown",
        en: "\"BSD\" without a variant: redistribution conditions differ between 0/2/3/4-clause BSD; check the license file.",
        ru: "«BSD» без варианта: условия распространения у BSD с 0/2/3/4 пунктами различаются; проверьте файл лицензии.",
        kk: "Нұсқасы көрсетілмеген «BSD»: 0/2/3/4 тармақты BSD-де тарату шарттары әртүрлі; лицензия файлын тексеріңіз.",
    },
    Msg {
        id: "cc.non_commercial",
        en: "The CC BY-NC license does not permit commercial use.",
        ru: "Лицензия CC BY-NC не разрешает коммерческое использование.",
        kk: "CC BY-NC лицензиясы коммерциялық пайдалануға рұқсат бермейді.",
    },
    Msg {
        id: "cc.sa_distill_unsettled",
        en: "Whether a model trained on this model's outputs is Adapted Material under a ShareAlike license is unsettled; if it is, sharing it triggers ShareAlike.",
        ru: "Не решено, считается ли модель, обученная на выходах этой модели, адаптированным материалом по лицензии ShareAlike; если да, её распространение подпадает под ShareAlike.",
        kk: "Осы модельдің шығыстарымен оқытылған модель ShareAlike лицензиясы бойынша бейімделген материал болып саналатыны анықталмаған; егер солай болса, оны тарату ShareAlike шартына бағынады.",
    },
    Msg {
        id: "openrail.variant_unknown",
        en: "Generic OpenRAIL tag: the exact OpenRAIL variant (and its use restrictions) is not named; read the license file.",
        ru: "Общий тег OpenRAIL: точный вариант OpenRAIL (и его ограничения использования) не указан; прочитайте файл лицензии.",
        kk: "Жалпы OpenRAIL тегі: OpenRAIL-дің нақты нұсқасы (және оның пайдалану шектеулері) көрсетілмеген; лицензия файлын оқыңыз.",
    },
    Msg {
        id: "llama.no_improving_other_llms",
        en: "This Llama license forbids using the model or its outputs to improve any other large language model; allowed only if the trained model is the same Llama version or a derivative of it.",
        ru: "Эта лицензия Llama запрещает использовать модель или её выходы для улучшения других больших языковых моделей; разрешено, только если обучаемая модель — та же версия Llama или её производная.",
        kk: "Бұл Llama лицензиясы модельді немесе оның шығыстарын басқа үлкен тілдік модельдерді жақсартуға пайдалануға тыйым салады; оқытылатын модель Llama-ның сол нұсқасы немесе оның туындысы болса ғана рұқсат етіледі.",
    },
    Msg {
        id: "llama.version_unknown",
        en: "Llama license without a version: versions differ (distillation, attribution, naming); identify the exact version.",
        ru: "Лицензия Llama без версии: версии различаются (дистилляция, указание авторства, имена); определите точную версию.",
        kk: "Нұсқасы жоқ Llama лицензиясы: нұсқалар әртүрлі (дистилляция, авторлықты көрсету, атаулар); нақты нұсқасын анықтаңыз.",
    },
    Msg {
        id: "gemma.distribution_terms_unverified",
        en: "Gemma Terms of Use §3.1 distribution conditions are encoded from memory and were not re-verified for this matrix version; check the current terms.",
        ru: "Условия распространения Gemma Terms of Use §3.1 заданы по памяти и не перепроверены для этой версии матрицы; сверьтесь с актуальными условиями.",
        kk: "Gemma Terms of Use §3.1 тарату шарттары жадтан енгізілген және матрицаның осы нұсқасы үшін қайта тексерілмеген; қолданыстағы шарттарды тексеріңіз.",
    },
    Msg {
        id: "qwen_research.non_commercial",
        en: "The Qwen RESEARCH LICENSE AGREEMENT grants rights for non-commercial (research or evaluation) purposes only.",
        ru: "Qwen RESEARCH LICENSE AGREEMENT даёт права только для некоммерческих целей (исследования или оценки).",
        kk: "Qwen RESEARCH LICENSE AGREEMENT құқықтарды тек коммерциялық емес мақсаттарға (зерттеу немесе бағалау) береді.",
    },
    Msg {
        id: "tongyi.no_improving_other_llms",
        en: "The Tongyi Qianwen license forbids using the materials or outputs to improve any other large language model; allowed only if the trained model is Tongyi Qianwen or a derivative of it.",
        ru: "Лицензия Tongyi Qianwen запрещает использовать материалы или выходы для улучшения других больших языковых моделей; разрешено, только если обучаемая модель — Tongyi Qianwen или её производная.",
        kk: "Tongyi Qianwen лицензиясы материалдарды немесе шығыстарды басқа үлкен тілдік модельдерді жақсартуға пайдалануға тыйым салады; оқытылатын модель Tongyi Qianwen немесе оның туындысы болса ғана рұқсат етіледі.",
    },
    Msg {
        id: "tongyi_research.terms_unverified",
        en: "Tongyi Qianwen RESEARCH license: terms beyond non-commercial research use are not encoded; read the agreement.",
        ru: "Лицензия Tongyi Qianwen RESEARCH: условия сверх некоммерческого исследовательского использования не заданы; прочитайте соглашение.",
        kk: "Tongyi Qianwen RESEARCH лицензиясы: коммерциялық емес зерттеу мақсатынан тыс шарттар енгізілмеген; келісімді оқыңыз.",
    },
    Msg {
        id: "tongyi_research.non_commercial",
        en: "The Tongyi Qianwen RESEARCH license is for non-commercial research use.",
        ru: "Лицензия Tongyi Qianwen RESEARCH — только для некоммерческих исследований.",
        kk: "Tongyi Qianwen RESEARCH лицензиясы тек коммерциялық емес зерттеуге арналған.",
    },
    Msg {
        id: "deepseek.distribution_terms_partial",
        en: "DeepSeek License §4 distribution conditions are only partly encoded (use-restriction flow-down and license copy verified); hosting the model for third parties also counts as distribution.",
        ru: "Условия распространения DeepSeek License §4 заданы лишь частично (проверены передача ограничений использования и приложение копии лицензии); размещение модели для третьих лиц тоже считается распространением.",
        kk: "DeepSeek License §4 тарату шарттары ішінара ғана енгізілген (пайдалану шектеулерін беру және лицензия көшірмесі тексерілген); модельді үшінші тұлғалар үшін орналастыру да тарату болып саналады.",
    },
    Msg {
        id: "mrl.research_only",
        en: "The Mistral AI Research License permits only research, non-profit and non-commercial use.",
        ru: "Mistral AI Research License разрешает только исследовательское и некоммерческое использование, в том числе некоммерческими организациями.",
        kk: "Mistral AI Research License тек зерттеуге және коммерциялық емес пайдалануға, соның ішінде коммерциялық емес ұйымдарға рұқсат береді.",
    },
    Msg {
        id: "mrl.derivative_distribution_unverified",
        en: "Distribution terms for derivatives under the Mistral AI Research License are not fully encoded; read §2 and §4.",
        ru: "Условия распространения производных по Mistral AI Research License заданы не полностью; прочитайте §2 и §4.",
        kk: "Mistral AI Research License бойынша туындыларды тарату шарттары толық енгізілмеген; §2 және §4 оқыңыз.",
    },
    Msg {
        id: "falcon.variant_unknown",
        en: "TII Falcon licenses differ by version (e.g. the Falcon 180B license forbids hosting as an API without permission; attribution wording varies); read the model's license.",
        ru: "Лицензии TII Falcon различаются по версиям (например, лицензия Falcon 180B запрещает размещение в виде API без разрешения; формулировки указания авторства разные); прочитайте лицензию модели.",
        kk: "TII Falcon лицензиялары нұсқа бойынша әртүрлі (мысалы, Falcon 180B лицензиясы рұқсатсыз API ретінде орналастыруға тыйым салады; авторлықты көрсету мәтіні әртүрлі); модель лицензиясын оқыңыз.",
    },
    Msg {
        id: "lfm.revenue_threshold",
        en: "LFM Open License: commercial rights apply only to entities below USD 10M annual revenue; confirm eligibility.",
        ru: "LFM Open License: коммерческие права действуют только для организаций с годовой выручкой менее 10 млн USD; подтвердите соответствие.",
        kk: "LFM Open License: коммерциялық құқықтар тек жылдық табысы 10 млн USD-ден төмен ұйымдарға қолданылады; сәйкестікті растаңыз.",
    },
    Msg {
        id: "lfm.terms_unverified",
        en: "LFM Open License terms for derivatives and redistribution are not fully encoded; read the license.",
        ru: "Условия LFM Open License для производных и распространения заданы не полностью; прочитайте лицензию.",
        kk: "LFM Open License-тің туындылар мен тарату шарттары толық енгізілмеген; лицензияны оқыңыз.",
    },
    Msg {
        id: "@op.local_use", en: "local use", ru: "локальное использование", kk: "жергілікті пайдалану"
    },
    Msg {
        id: "@op.commercial_use",
        en: "commercial use",
        ru: "коммерческое использование",
        kk: "коммерциялық пайдалану",
    },
    Msg {
        id: "@op.modify_weights", en: "modifying weights", ru: "изменение весов", kk: "салмақтарды өзгерту"
    },
    Msg { id: "@op.quantize", en: "quantization", ru: "квантование", kk: "кванттау" },
    Msg { id: "@op.merge", en: "merging", ru: "слияние", kk: "біріктіру" },
    Msg {
        id: "@op.create_derivative",
        en: "creating a derivative model",
        ru: "создание производной модели",
        kk: "туынды модель жасау",
    },
    Msg { id: "@op.distill", en: "distillation", ru: "дистилляция", kk: "дистилляция" },
    Msg { id: "@op.redistribute", en: "redistribution", ru: "распространение", kk: "тарату" },
    Msg {
        id: "@op.redistribute_derivative",
        en: "redistributing a derivative model",
        ru: "распространение производной модели",
        kk: "туынды модельді тарату",
    },
    // fusion
    Msg {
        id: "architecture_mismatch",
        en: "architectures differ: {architectures} / model_type {model_types}",
        ru: "Архитектуры различаются: {architectures} / model_type {model_types}",
        kk: "Архитектуралар әртүрлі: {architectures} / model_type {model_types}",
    },
    Msg {
        id: "architecture_unknown",
        en: "config.json declares no architecture",
        ru: "В config.json не указана архитектура",
        kk: "config.json ішінде архитектура көрсетілмеген",
    },
    Msg {
        id: "dimension_mismatch",
        en: "{key} differs: {values}",
        ru: "{key} различается: {values}",
        kk: "{key} әртүрлі: {values}",
    },
    Msg {
        id: "tensor_set_mismatch",
        en: "tensor names/shapes differ: missing per model {missing}, extra per model {extra}, {shape_mismatches} shape mismatches (e.g. {examples})",
        ru: "Имена или формы тензоров различаются: недостаёт по моделям {missing}, лишних по моделям {extra}, несовпадений формы: {shape_mismatches} (например, {examples})",
        kk: "Тензорлардың атаулары немесе пішіндері әртүрлі: модельдер бойынша жетіспейтіні {missing}, артығы {extra}, пішін сәйкессіздігі: {shape_mismatches} (мысалы, {examples})",
    },
    Msg {
        id: "layer_structure_mismatch",
        en: "per-layer tensors differ in names or shapes; blocks cannot be stacked",
        ru: "Тензоры слоёв различаются именами или формами; блоки нельзя сложить стопкой",
        kk: "Қабат тензорларының атаулары немесе пішіндері әртүрлі; блоктарды бірінің үстіне бірін қоюға болмайды",
    },
    Msg {
        id: "mixed_dtypes",
        en: "inputs store {dtypes}; arithmetic runs in f32 and the output uses the reference dtype",
        ru: "Входные модели хранят типы {dtypes}; вычисления идут в f32, результат — в типе опорной модели",
        kk: "Кіріс модельдер {dtypes} типтерін сақтайды; есептеу f32-де жүреді, нәтиже тірек модельдің типінде болады",
    },
    Msg {
        id: "tokenizer_specials_differ",
        en: "{a} and {b} share vocabulary and merges but differ in added/special tokens; the output takes the tokenizer of the chosen donor",
        ru: "{a} и {b} имеют общий словарь и слияния, но различаются добавленными/специальными токенами; результат получает токенизатор выбранного донора",
        kk: "{a} мен {b} сөздігі мен біріктірулері ортақ, бірақ қосылған/арнайы токендері әртүрлі; нәтиже таңдалған донордың токенизаторын алады",
    },
    Msg {
        id: "tokenizer_incompatible",
        en: "{a} and {b} use different vocabularies: embedding rows mean different tokens",
        ru: "{a} и {b} используют разные словари: строки эмбеддингов означают разные токены",
        kk: "{a} мен {b} әртүрлі сөздіктерді пайдаланады: эмбеддинг жолдары әртүрлі токендерді білдіреді",
    },
    Msg {
        id: "tokenizer_unverifiable",
        en: "cannot compare tokenizers of {a} and {b} ({a_note} / {b_note})",
        ru: "Нельзя сравнить токенизаторы {a} и {b} ({a_note} / {b_note})",
        kk: "{a} мен {b} токенизаторларын салыстыру мүмкін емес ({a_note} / {b_note})",
    },
    Msg {
        id: "special_token_ids_differ",
        en: "config {key} differs: {values}; the output takes the tokenizer donor's ids",
        ru: "В config {key} различается: {values}; результат получает id донора токенизатора",
        kk: "config ішіндегі {key} әртүрлі: {values}; нәтиже токенизатор донорының id-лерін алады",
    },
    Msg {
        id: "distant_weights",
        en: "{a} and {b}: weighted cosine {cosine} — related but far apart; evaluate the result",
        ru: "{a} и {b}: взвешенный косинус {cosine} — родственные, но далёкие; оцените результат",
        kk: "{a} мен {b}: салмақталған косинус {cosine} — туыс, бірақ алыс; нәтижені бағалаңыз",
    },
    Msg {
        id: "unrelated_weights",
        en: "{a} and {b}: weighted cosine {cosine} (< {threshold}) — not fine-tunes of one base; averaging independently trained weights destroys both models",
        ru: "{a} и {b}: взвешенный косинус {cosine} (< {threshold}) — это не дообучения одной базы; усреднение независимо обученных весов разрушает обе модели",
        kk: "{a} мен {b}: салмақталған косинус {cosine} (< {threshold}) — бір негізден оқытылған модельдер емес; тәуелсіз оқытылған салмақтарды орташалау екі модельді де бұзады",
    },
    Msg {
        id: "lineage_unmeasured",
        en: "{a} and {b}: no comparable non-zero tensors",
        ru: "{a} и {b}: нет сравнимых ненулевых тензоров",
        kk: "{a} мен {b}: салыстыруға болатын нөлдік емес тензорлар жоқ",
    },
    Msg {
        id: "lineage_unmeasured.no_a",
        en: "weight similarity was not measured",
        ru: "Сходство весов не измерялось",
        kk: "Салмақтардың ұқсастығы өлшенбеді",
    },
    Msg {
        id: "lineage_contradiction",
        en: "{a}/{b}: the card declares a base link the weights do not show",
        ru: "{a}/{b}: карточка заявляет связь с базой, которой не видно по весам",
        kk: "{a}/{b}: карточкада салмақтарда көрінбейтін негізгі модельмен байланыс көрсетілген",
    },
    Msg {
        id: "no_base",
        en: "task-vector methods (Task Arithmetic, TIES, DARE) need a designated base model",
        ru: "Методам на векторах задач (Task Arithmetic, TIES, DARE) нужна указанная базовая модель",
        kk: "Тапсырма векторларына негізделген әдістерге (Task Arithmetic, TIES, DARE) көрсетілген негізгі модель қажет",
    },
    Msg {
        id: "slerp_needs_two",
        en: "SLERP interpolates exactly two models, got {count}",
        ru: "SLERP интерполирует ровно две модели, получено {count}",
        kk: "SLERP дәл екі модельді интерполяциялайды, берілгені: {count}",
    },
    Msg {
        id: "passthrough_unrelated",
        en: "layer stacking of unrelated models is structurally possible but its hidden states are not aligned; expect a broken model unless evaluated and healed by training",
        ru: "Наложение слоёв несвязанных моделей структурно возможно, но их скрытые состояния не согласованы; без оценки и дообучения ждите сломанную модель",
        kk: "Байланыссыз модельдердің қабаттарын қабаттау құрылымдық тұрғыдан мүмкін, бірақ олардың жасырын күйлері сәйкес емес; бағалау мен қосымша оқытусыз бұзылған модель күтіңіз",
    },
    Msg {
        id: "suggestion.knowledge_distillation.logit",
        en: "weights cannot be merged; transfer {teacher}'s behaviour to {student} by training on its token distributions (needs a training run and data; not done by nano-fusion)",
        ru: "Веса нельзя слить; перенесите поведение {teacher} в {student} обучением на его распределениях токенов (нужны обучение и данные; nano-fusion этого не делает)",
        kk: "Салмақтарды біріктіру мүмкін емес; {teacher} мінез-құлқын {student} моделіне оның токен үлестірімдерімен оқыту арқылы көшіріңіз (оқыту мен деректер қажет; nano-fusion мұны жасамайды)",
    },
    Msg {
        id: "suggestion.knowledge_distillation.sequence_level",
        en: "weights cannot be merged; transfer {teacher}'s behaviour to {student} by training on its generated text (vocabularies differ) (needs a training run and data; not done by nano-fusion)",
        ru: "Веса нельзя слить; перенесите поведение {teacher} в {student} обучением на сгенерированном им тексте (словари различаются) (нужны обучение и данные; nano-fusion этого не делает)",
        kk: "Салмақтарды біріктіру мүмкін емес; {teacher} мінез-құлқын {student} моделіне ол генерациялаған мәтінмен оқыту арқылы көшіріңіз (сөздіктер әртүрлі) (оқыту мен деректер қажет; nano-fusion мұны жасамайды)",
    },
    Msg {
        id: "suggestion.mixture_of_experts",
        en: "same architecture and tokenizer but unrelated weights: keep each model's MLPs as experts behind a router trained on data (and attention/embeddings from one donor); needs training",
        ru: "Архитектура и токенизатор совпадают, но веса не связаны: оставьте MLP каждой модели экспертами за маршрутизатором, обученным на данных (внимание и эмбеддинги — от одного донора); нужно обучение",
        kk: "Архитектура мен токенизатор бірдей, бірақ салмақтар байланыссыз: әр модельдің MLP-ін деректермен оқытылған маршрутизатордың артындағы эксперт ретінде қалдырыңыз (зейін мен эмбеддингтер — бір донордан); оқыту қажет",
    },
    Msg {
        id: "suggestion.layer_stacking",
        en: "a passthrough (frankenmerge) is structurally possible but unaligned hidden states make it unlikely to work without healing; only with an evaluation",
        ru: "Passthrough (frankenmerge) структурно возможен, но из-за несогласованных скрытых состояний без дообучения он вряд ли сработает; только с оценкой",
        kk: "Passthrough (frankenmerge) құрылымдық тұрғыдан мүмкін, бірақ сәйкес емес жасырын күйлер салдарынан қосымша оқытусыз сәтті болуы екіталай; тек бағалаумен",
    },
    Msg {
        id: "suggestion.not_possible.not_language_models",
        en: "the inputs are not all language models with known architectures; neither weight merging nor distillation can be set up automatically",
        ru: "Не все входные модели — языковые модели с известной архитектурой; ни слияние весов, ни дистилляцию нельзя настроить автоматически",
        kk: "Барлық кіріс модельдер белгілі архитектурасы бар тілдік модель емес; салмақтарды біріктіруді де, дистилляцияны да автоматты түрде баптау мүмкін емес",
    },
    Msg {
        id: "suggestion.not_possible.no_method",
        en: "no merge method applies to these inputs",
        ru: "Ни один метод слияния не подходит для этих моделей",
        kk: "Бұл модельдерге біріктірудің бірде-бір әдісі сәйкес келмейді",
    },
    // compat
    Msg {
        id: "compat.format_unsupported",
        en: "format {format} is not supported by llama-server (GGUF only)",
        ru: "Формат {format} не поддерживается llama-server (только GGUF)",
        kk: "{format} пішімін llama-server қолдамайды (тек GGUF)",
    },
    Msg {
        id: "compat.file_missing",
        en: "file {path} is missing",
        ru: "Файл {path} отсутствует",
        kk: "{path} файлы жоқ",
    },
    Msg {
        id: "compat.endpoint_needs_provider",
        en: "endpoint models are served by a provider backend",
        ru: "Модели-эндпоинты обслуживает бэкенд провайдера",
        kk: "Эндпоинт модельдеріне провайдер бэкенді қызмет көрсетеді",
    },
    Msg {
        id: "compat.architecture_unknown",
        en: "architecture unknown (no GGUF metadata); runtime support not checked",
        ru: "Архитектура неизвестна (нет метаданных GGUF); поддержка рантаймом не проверена",
        kk: "Архитектура белгісіз (GGUF метадеректері жоқ); орындау ортасының қолдауы тексерілмеген",
    },
    Msg {
        id: "compat.context_exceeds_trained",
        en: "context {context} exceeds the trained context {trained}",
        ru: "Контекст {context} больше обученного контекста {trained}",
        kk: "{context} контексті оқытылған {trained} контекстінен үлкен",
    },
    Msg {
        id: "compat.threads_exceed_cores",
        en: "{threads} threads > {cores} physical cores (TD-014: slower on SMT siblings)",
        ru: "Потоков {threads} > физических ядер {cores} (TD-014: на SMT-соседях медленнее)",
        kk: "Ағындар {threads} > физикалық ядролар {cores} (TD-014: SMT көршілерінде баяуырақ)",
    },
    Msg {
        id: "compat.ram_limit_not_enforced",
        en: "ram_limit_bytes is not enforced by this backend (use a cgroup/container limit)",
        ru: "ram_limit_bytes этим бэкендом не применяется (используйте ограничение cgroup/контейнера)",
        kk: "ram_limit_bytes бұл бэкендте қолданылмайды (cgroup/контейнер шектеуін пайдаланыңыз)",
    },
    Msg {
        id: "compat.license_needs_acceptance",
        en: "license `{license}` requires explicit acceptance (TD-004)",
        ru: "Лицензия «{license}» требует явного принятия (TD-004)",
        kk: "«{license}» лицензиясы анық қабылдауды талап етеді (TD-004)",
    },
    Msg {
        id: "compat.no_tokenizer",
        en: "model metadata has no tokenizer",
        ru: "В метаданных модели нет токенизатора",
        kk: "Модель метадеректерінде токенизатор жоқ",
    },
    Msg {
        id: "compat.insufficient_ram",
        en: "insufficient RAM: needs ~{needed_mib} MiB, {available_mib} MiB available",
        ru: "Недостаточно RAM: нужно ~{needed_mib} МиБ, доступно {available_mib} МиБ",
        kk: "RAM жеткіліксіз: ~{needed_mib} МиБ қажет, {available_mib} МиБ қолжетімді",
    },
    Msg {
        id: "compat.ram_over_80_percent",
        en: "model would use more than 80% of available RAM",
        ru: "Модель займёт более 80% доступной RAM",
        kk: "Модель қолжетімді RAM-ның 80%-ынан астамын алады",
    },
    Msg {
        id: "compat.memory_estimated",
        en: "memory is an estimate from metadata; refined after the first load",
        ru: "Память — оценка по метаданным; уточнится после первой загрузки",
        kk: "Жад — метадеректер бойынша бағалау; алғашқы жадқа жүктеуден кейін нақтыланады",
    },
    Msg {
        id: "compat.mock_insufficient_ram",
        en: "insufficient RAM (mock)",
        ru: "Недостаточно RAM (mock)",
        kk: "RAM жеткіліксіз (mock)",
    },
    Msg {
        id: "compat.wrong_provider",
        en: "model belongs to provider `{provider}`, not `{backend_provider}`",
        ru: "Модель принадлежит провайдеру «{provider}», а не «{backend_provider}»",
        kk: "Модель «{backend_provider}» емес, «{provider}» провайдеріне тиесілі",
    },
    Msg {
        id: "compat.local_needs_llama_server",
        en: "local files are served by llama-server",
        ru: "Локальные файлы обслуживает llama-server",
        kk: "Жергілікті файлдарға llama-server қызмет көрсетеді",
    },
    Msg {
        id: "compat.remote_disabled",
        en: "remote providers are disabled (inference.allow_remote = false)",
        ru: "Удалённые провайдеры отключены (inference.allow_remote = false)",
        kk: "Қашықтағы провайдерлер өшірілген (inference.allow_remote = false)",
    },
    Msg {
        id: "compat.remote_leaves_machine",
        en: "remote provider: requests leave this machine; the request must also allow remote",
        ru: "Удалённый провайдер: запросы уходят с этого компьютера; запрос тоже должен разрешать удалённое выполнение",
        kk: "Қашықтағы провайдер: сұраулар осы компьютерден шығады; сұрау да қашықтан орындауға рұқсат беруі керек",
    },
    Msg {
        id: "compat.external_memory_unaccounted",
        en: "external local server: its memory is not accounted by Nano",
        ru: "Внешний локальный сервер: его память Nano не учитывает",
        kk: "Сыртқы жергілікті сервер: оның жадын Nano есепке алмайды",
    },
    Msg {
        id: "compat.exceeds_ram_budget",
        en: "exceeds the profile RAM budget: needs ~{needed_mib} MiB, budget {budget_mib} MiB",
        ru: "Превышает бюджет RAM профиля: нужно ~{needed_mib} МиБ, бюджет {budget_mib} МиБ",
        kk: "Профильдің RAM бюджетінен асады: ~{needed_mib} МиБ қажет, бюджет {budget_mib} МиБ",
    },
    Msg {
        id: "compat.license_not_accepted",
        en: "permission denied: model `{model}` is under `{license}`, which requires explicit acceptance (jafari-nano models accept-license {model})",
        ru: "Модель «{model}» под лицензией «{license}», которую нужно явно принять (jafari-nano models accept-license {model})",
        kk: "«{model}» моделі «{license}» лицензиясымен, оны анық қабылдау қажет (jafari-nano models accept-license {model})",
    },
    Msg {
        id: "compat.runtime_disabled",
        en: "{format} models run on the Jafari runtime, which is disabled here; llama-server needs GGUF",
        ru: "Модели {format} работают на рантайме Jafari, который здесь отключён; llama-server нужен GGUF",
        kk: "{format} модельдері Jafari орындау ортасында жұмыс істейді, ол мұнда өшірілген; llama-server үшін GGUF қажет",
    },
    Msg {
        id: "compat.estimate_weights_only",
        en: "memory estimate is the size of the stored weights only",
        ru: "Оценка памяти — только размер сохранённых весов",
        kk: "Жадты бағалау — тек сақталған салмақтардың өлшемі",
    },
    Msg {
        id: "compat.no_chat_template",
        en: "no chat template: completion only (send `prompt`)",
        ru: "Нет шаблона чата: только completion (отправляйте `prompt`)",
        kk: "Чат үлгісі жоқ: тек completion (`prompt` жіберіңіз)",
    },
    Msg {
        id: "compat.chat_unavailable",
        en: "chat unavailable: {error}; completion works",
        ru: "Чат недоступен: {error}; completion работает",
        kk: "Чат қолжетімсіз: {error}; completion жұмыс істейді",
    },
    Msg {
        id: "compat.context_capped",
        en: "context capped at the model's {positions} positions",
        ru: "Контекст ограничен {positions} позициями модели",
        kk: "Контекст модельдің {positions} позициясымен шектелген",
    },
    Msg {
        id: "compat.not_runnable",
        en: "not runnable on the Jafari runtime: {error}",
        ru: "Не запускается на рантайме Jafari: {error}",
        kk: "Jafari орындау ортасында іске қосылмайды: {error}",
    },
    Msg {
        id: "compat.cpu_only_runtime",
        en: "the Jafari runtime is CPU-only; the GPU is not used",
        ru: "Рантайм Jafari работает только на CPU; GPU не используется",
        kk: "Jafari орындау ортасы тек CPU-да жұмыс істейді; GPU пайдаланылмайды",
    },
    Msg {
        id: "device.no_gpu",
        en: "no GPU detected; using CPU",
        ru: "GPU не обнаружен; используется CPU",
        kk: "GPU табылмады; CPU пайдаланылады",
    },
    Msg {
        id: "device.cpu_only_build",
        en: "GPU detected but the runtime build is CPU-only; using CPU",
        ru: "GPU обнаружен, но сборка рантайма только для CPU; используется CPU",
        kk: "GPU табылды, бірақ орындау ортасының жинағы тек CPU-ға арналған; CPU пайдаланылады",
    },
    Msg {
        id: "device.gpu_api_unsupported",
        en: "detected GPU APIs are not supported by the runtime build; using CPU",
        ru: "Обнаруженные API GPU не поддерживаются сборкой рантайма; используется CPU",
        kk: "Табылған GPU API-лерін орындау ортасының жинағы қолдамайды; CPU пайдаланылады",
    },
    Msg {
        id: "device.vram_too_small",
        en: "GPU {index} ({name}) has too little VRAM budget ({budget_mib} MiB) for any layer; using CPU",
        ru: "У GPU {index} ({name}) слишком мал бюджет VRAM ({budget_mib} МиБ) даже для одного слоя; используется CPU",
        kk: "GPU {index} ({name}) VRAM бюджеті ({budget_mib} МиБ) бір қабатқа да жетпейді; CPU пайдаланылады",
    },
    Msg {
        id: "device.gpu_untested",
        en: "GPU offload path is not hardware-tested in this build of Nano",
        ru: "Путь выгрузки на GPU в этой сборке Nano не проверен на железе",
        kk: "Nano-ның бұл жинағында GPU-ға жүктеу жолы жабдықта тексерілмеген",
    },
    Msg {
        id: "device.partial_offload",
        en: "partial offload: {layers}/{total} layers on GPU",
        ru: "Частичная выгрузка: {layers}/{total} слоёв на GPU",
        kk: "Ішінара жүктеу: GPU-да {layers}/{total} қабат",
    },
    Msg {
        id: "jng.native_kernels",
        en: ".jng weights in RAM ≈ {ram_mib} MiB (file {file_mib} MiB, {bits} bits/param): {count} matrices run natively on the int4/int8 kernels ({formats})",
        ru: "Веса .jng в RAM ≈ {ram_mib} МиБ (файл {file_mib} МиБ, {bits} бит/параметр): {count} матриц работают нативно на ядрах int4/int8 ({formats})",
        kk: "RAM-дағы .jng салмақтары ≈ {ram_mib} МиБ (файл {file_mib} МиБ, {bits} бит/параметр): {count} матрица int4/int8 ядроларында тікелей жұмыс істейді ({formats})",
    },
    Msg {
        id: "jng.decoded_at_load",
        en: "{count} matrices are decoded to {formats} at load ({mib} MiB; codecs {codecs})",
        ru: "{count} матриц декодируются в {formats} при загрузке ({mib} МиБ; кодеки {codecs})",
        kk: "{count} матрица жадқа жүктеу кезінде {formats} пішіміне декодталады ({mib} МиБ; кодектер {codecs})",
    },
    Msg {
        id: "jng.decoded_to_floats",
        en: ".jng weights in RAM ≈ {ram_mib} MiB (file {file_mib} MiB, {bits} bits/param): codecs {codecs} are decoded to floats ({formats}) at load — no memory saving over the source model",
        ru: "Веса .jng в RAM ≈ {ram_mib} МиБ (файл {file_mib} МиБ, {bits} бит/параметр): кодеки {codecs} при загрузке декодируются в числа с плавающей точкой ({formats}) — без экономии памяти относительно исходной модели",
        kk: "RAM-дағы .jng салмақтары ≈ {ram_mib} МиБ (файл {file_mib} МиБ, {bits} бит/параметр): {codecs} кодектері жадқа жүктеу кезінде қалқымалы нүктелі сандарға ({formats}) декодталады — бастапқы модельмен салыстырғанда жад үнемделмейді",
    },
    Msg {
        id: "jng.float_weights",
        en: ".jng weights in RAM ≈ {ram_mib} MiB (file {file_mib} MiB, {bits} bits/param): weights are read as floats (bf16/f32), like the source model",
        ru: "Веса .jng в RAM ≈ {ram_mib} МиБ (файл {file_mib} МиБ, {bits} бит/параметр): веса читаются как числа с плавающей точкой (bf16/f32), как у исходной модели",
        kk: "RAM-дағы .jng салмақтары ≈ {ram_mib} МиБ (файл {file_mib} МиБ, {bits} бит/параметр): салмақтар бастапқы модельдегідей қалқымалы нүктелі сандар (bf16/f32) ретінде оқылады",
    },
    // fit
    Msg {
        id: "fit.ram_unknown",
        en: "RAM size is unknown on this system; set the memory budget explicitly",
        ru: "Объём RAM в этой системе неизвестен; задайте бюджет памяти явно",
        kk: "Бұл жүйеде RAM көлемі белгісіз; жад бюджетін анық көрсетіңіз",
    },
    Msg {
        id: "fit.in_ram",
        en: "weights {weights_gib} GiB + KV({context} tokens) and buffers {other_gib} GiB fit into {usable_gib} GiB usable RAM",
        ru: "Веса {weights_gib} ГиБ + KV на {context} токенов и буферы {other_gib} ГиБ помещаются в {usable_gib} ГиБ доступной RAM",
        kk: "Салмақтар {weights_gib} ГиБ + {context} токенге арналған KV және буферлер {other_gib} ГиБ пайдалануға болатын {usable_gib} ГиБ RAM-ға сыяды",
    },
    Msg {
        id: "fit.cannot_run_overhead",
        en: "even without weights, KV({context} tokens) and buffers need {other_gib} GiB of {usable_gib} GiB usable RAM",
        ru: "Даже без весов KV на {context} токенов и буферам нужно {other_gib} ГиБ из {usable_gib} ГиБ доступной RAM",
        kk: "Салмақтарсыз да {context} токенге арналған KV мен буферлерге пайдалануға болатын {usable_gib} ГиБ RAM ішінен {other_gib} ГиБ қажет",
    },
    Msg {
        id: "fit.cannot_run_streaming.dense",
        en: "weights {weights_gib} GiB do not fit into {usable_gib} GiB usable RAM; streaming them from {storage} {disk_mbps} MB/s ({rate_source}) would take ~{seconds_per_token} s per token (dense: every token scans all weights, larger than the page cache, so almost nothing is served from it)",
        ru: "Веса {weights_gib} ГиБ не помещаются в {usable_gib} ГиБ доступной RAM; чтение их с {storage} {disk_mbps} МБ/с ({rate_source}) заняло бы ~{seconds_per_token} с на токен (плотная модель: каждый токен читает все веса, они больше страничного кэша, поэтому из кэша почти ничего не берётся)",
        kk: "Салмақтар {weights_gib} ГиБ пайдалануға болатын {usable_gib} ГиБ RAM-ға сыймайды; оларды {storage} құрылғысынан ({disk_mbps} МБ/с, {rate_source}) оқу бір токенге ~{seconds_per_token} с алар еді (тығыз модель: әр токен барлық салмақтарды оқиды, олар бет кэшінен үлкен, сондықтан кэштен іс жүзінде ештеңе алынбайды)",
    },
    Msg {
        id: "fit.cannot_run_streaming.moe",
        en: "weights {weights_gib} GiB do not fit into {usable_gib} GiB usable RAM; streaming them from {storage} {disk_mbps} MB/s ({rate_source}) would take ~{seconds_per_token} s per token (MoE: {active_pct} % of the weights read per token, ~{cache_pct} % of them from the page cache)",
        ru: "Веса {weights_gib} ГиБ не помещаются в {usable_gib} ГиБ доступной RAM; чтение их с {storage} {disk_mbps} МБ/с ({rate_source}) заняло бы ~{seconds_per_token} с на токен (MoE: на токен читается {active_pct} % весов, ~{cache_pct} % из них — из страничного кэша)",
        kk: "Салмақтар {weights_gib} ГиБ пайдалануға болатын {usable_gib} ГиБ RAM-ға сыймайды; оларды {storage} құрылғысынан ({disk_mbps} МБ/с, {rate_source}) оқу бір токенге ~{seconds_per_token} с алар еді (MoE: бір токенге салмақтардың {active_pct} % оқылады, олардың ~{cache_pct} % бет кэшінен алынады)",
    },
    Msg {
        id: "fit.offload",
        en: "weights {weights_gib} GiB exceed {usable_gib} GiB usable RAM; they are memory-mapped and re-read from disk",
        ru: "Веса {weights_gib} ГиБ больше {usable_gib} ГиБ доступной RAM; они отображаются в память и перечитываются с диска",
        kk: "Салмақтар {weights_gib} ГиБ пайдалануға болатын {usable_gib} ГиБ RAM-нан үлкен; олар жадқа бейнеленіп, дискіден қайта оқылады",
    },
    Msg {
        id: "offload.dense",
        en: "performance warning: weights stream from {storage} {disk_mbps} MB/s ({rate_source}); estimated ≤ {tps} tokens/s (dense: every token scans all weights, larger than the page cache, so almost nothing is served from it). A smaller precision or more RAM avoids this",
        ru: "Предупреждение о производительности: веса читаются с {storage} {disk_mbps} МБ/с ({rate_source}); оценка ≤ {tps} токенов/с (плотная модель: каждый токен читает все веса, они больше страничного кэша, поэтому из кэша почти ничего не берётся). Меньшая точность или больше RAM устранят это",
        kk: "Өнімділік туралы ескерту: салмақтар {storage} құрылғысынан ({disk_mbps} МБ/с, {rate_source}) оқылады; бағалау ≤ {tps} токен/с (тығыз модель: әр токен барлық салмақтарды оқиды, олар бет кэшінен үлкен, сондықтан кэштен іс жүзінде ештеңе алынбайды). Төменірек дәлдік немесе көбірек RAM бұны болдырмайды",
    },
    Msg {
        id: "offload.moe",
        en: "performance warning: weights stream from {storage} {disk_mbps} MB/s ({rate_source}); estimated ≤ {tps} tokens/s (MoE: {active_pct} % of the weights read per token, ~{cache_pct} % of them from the page cache). A smaller precision or more RAM avoids this",
        ru: "Предупреждение о производительности: веса читаются с {storage} {disk_mbps} МБ/с ({rate_source}); оценка ≤ {tps} токенов/с (MoE: на токен читается {active_pct} % весов, ~{cache_pct} % из них — из страничного кэша). Меньшая точность или больше RAM устранят это",
        kk: "Өнімділік туралы ескерту: салмақтар {storage} құрылғысынан ({disk_mbps} МБ/с, {rate_source}) оқылады; бағалау ≤ {tps} токен/с (MoE: бір токенге салмақтардың {active_pct} % оқылады, олардың ~{cache_pct} % бет кэшінен алынады). Төменірек дәлдік немесе көбірек RAM бұны болдырмайды",
    },
    Msg { id: "@storage.nvme", en: "NVMe", ru: "NVMe", kk: "NVMe" },
    Msg { id: "@storage.ssd", en: "SSD", ru: "SSD", kk: "SSD" },
    Msg { id: "@storage.hdd", en: "HDD", ru: "HDD", kk: "HDD" },
    Msg {
        id: "@storage.network", en: "network storage", ru: "сетевого хранилища", kk: "желілік қойма"
    },
    Msg {
        id: "@storage.virtual", en: "virtual disk", ru: "виртуального диска", kk: "виртуалды диск"
    },
    Msg { id: "@storage.memory", en: "RAM disk", ru: "RAM-диска", kk: "RAM-диск" },
    Msg {
        id: "@storage.unknown",
        en: "storage of unknown type",
        ru: "накопителя неизвестного типа",
        kk: "түрі белгісіз қойма",
    },
    Msg { id: "@rate_source.measured", en: "measured", ru: "измерено", kk: "өлшенген" },
    Msg { id: "@rate_source.assumed", en: "assumed", ru: "предположение", kk: "болжамды" },
    // download
    Msg {
        id: "download.interrupted_by_restart",
        en: "interrupted by a restart",
        ru: "Прервано перезапуском",
        kk: "Қайта іске қосу салдарынан үзілді",
    },
    Msg {
        id: "download.token_required",
        en: "token required: supply the access token again and resume",
        ru: "Нужен токен: укажите токен доступа снова и продолжите",
        kk: "Токен қажет: қатынау токенін қайта енгізіп, жалғастырыңыз",
    },
    Msg {
        id: "download.token_required_files",
        en: "token required for {files}: supply the access token again and resume",
        ru: "Нужен токен для {files}: укажите токен доступа снова и продолжите",
        kk: "{files} үшін токен қажет: қатынау токенін қайта енгізіп, жалғастырыңыз",
    },
    Msg {
        id: "download.no_space",
        en: "resource limit: not enough free space in {dir}: need {need} (remaining {remaining} + margin {margin}), available {available}",
        ru: "Недостаточно свободного места в {dir}: нужно {need} (осталось скачать {remaining} + запас {margin}), доступно {available}",
        kk: "{dir} ішінде бос орын жеткіліксіз: {need} қажет (жүктеп алуға қалғаны {remaining} + қор {margin}), қолжетімді {available}",
    },
    Msg {
        id: "download.cannot_create",
        en: "cannot create {path}: {error}",
        ru: "Не удалось создать {path}: {error}",
        kk: "{path} жасау мүмкін болмады: {error}",
    },
    Msg {
        id: "download.cannot_prepare",
        en: "cannot prepare {path}: {error}",
        ru: "Не удалось подготовить {path}: {error}",
        kk: "{path} дайындау мүмкін болмады: {error}",
    },
    Msg {
        id: "download.cannot_truncate",
        en: "cannot truncate {path}: {error}",
        ru: "Не удалось обрезать {path}: {error}",
        kk: "{path} қысқарту мүмкін болмады: {error}",
    },
    Msg {
        id: "download.cannot_open",
        en: "cannot open {path}: {error}",
        ru: "Не удалось открыть {path}: {error}",
        kk: "{path} ашу мүмкін болмады: {error}",
    },
    Msg {
        id: "download.cannot_write",
        en: "cannot write {path}: {error}",
        ru: "Не удалось записать {path}: {error}",
        kk: "{path} жазу мүмкін болмады: {error}",
    },
    Msg {
        id: "download.cannot_move",
        en: "cannot move the file into {path}: {error}",
        ru: "Не удалось переместить файл в {path}: {error}",
        kk: "Файлды {path} орнына жылжыту мүмкін болмады: {error}",
    },
    Msg {
        id: "download.cannot_resolve",
        en: "cannot resolve {path}: {error}",
        ru: "Не удалось разрешить путь {path}: {error}",
        kk: "{path} жолын анықтау мүмкін болмады: {error}",
    },
    Msg {
        id: "download.no_parent",
        en: "{path} has no parent directory",
        ru: "У {path} нет родительского каталога",
        kk: "{path} жолының ата-каталогы жоқ",
    },
    Msg {
        id: "download.outside_destination",
        en: "{path} resolves outside the destination directory (symlink?)",
        ru: "{path} указывает за пределы каталога назначения (символическая ссылка?)",
        kk: "{path} мақсатты каталогтан тыс жерге сілтейді (символдық сілтеме ме?)",
    },
    Msg {
        id: "download.symlink",
        en: "{path} is a symbolic link",
        ru: "{path} — символическая ссылка",
        kk: "{path} — символдық сілтеме",
    },
    Msg {
        id: "download.gave_up_restarts",
        en: "{cause}; gave up after {restarts} restarts",
        ru: "{cause}; остановлено, перезапусков: {restarts}",
        kk: "{cause}; қайта бастау саны: {restarts}, тоқтатылды",
    },
    Msg {
        id: "download.gave_up_attempts",
        en: "{cause} (gave up after {attempts} attempts)",
        ru: "{cause} (остановлено, попыток: {attempts})",
        kk: "{cause} (әрекет саны: {attempts}, тоқтатылды)",
    },
    Msg {
        id: "download.size_mismatch",
        en: "size mismatch for {file}: expected {expected} bytes, got {actual}",
        ru: "Размер {file} не совпадает: ожидалось {expected} байт, получено {actual}",
        kk: "{file} өлшемі сәйкес емес: {expected} байт күтілді, алынғаны {actual}",
    },
    Msg {
        id: "download.size_mismatch_server",
        en: "size mismatch for {file}: expected {expected} bytes, server reports {reported}",
        ru: "Размер {file} не совпадает: ожидалось {expected} байт, сервер сообщает {reported}",
        kk: "{file} өлшемі сәйкес емес: {expected} байт күтілді, сервер хабарлағаны {reported}",
    },
    Msg {
        id: "download.hash_mismatch",
        en: "SHA-256 mismatch for {file}: expected {expected}, actual {actual}",
        ru: "SHA-256 {file} не совпадает: ожидалось {expected}, получено {actual}",
        kk: "{file} SHA-256 сәйкес емес: күтілгені {expected}, алынғаны {actual}",
    },
    Msg {
        id: "download.too_large",
        en: "server sent more than the expected {limit} bytes for {file}",
        ru: "Сервер прислал больше ожидаемых {limit} байт для {file}",
        kk: "Сервер {file} үшін күтілген {limit} байттан көп жіберді",
    },
    Msg {
        id: "download.bad_content_range",
        en: "206 response without a valid Content-Range",
        ru: "Ответ 206 без корректного Content-Range",
        kk: "Дұрыс Content-Range жоқ 206 жауабы",
    },
    Msg {
        id: "download.wrong_resume_offset",
        en: "server resumed at byte {got} instead of {expected}",
        ru: "Сервер продолжил с байта {got} вместо {expected}",
        kk: "Сервер {expected} байттың орнына {got} байттан жалғастырды",
    },
    Msg {
        id: "download.changed_on_server",
        en: "the file changed on the server",
        ru: "Файл изменился на сервере",
        kk: "Файл серверде өзгерді",
    },
    Msg {
        id: "download.range_not_satisfiable",
        en: "range not satisfiable",
        ru: "Сервер не может выдать запрошенный диапазон",
        kk: "Сервер сұралған ауқымды бере алмайды",
    },
    Msg {
        id: "download.access_denied",
        en: "HTTP {status}: access denied — the file requires authentication or the model is gated (supply a valid access token and accept the model's terms on the hub)",
        ru: "HTTP {status}: доступ запрещён — файл требует аутентификации или модель закрыта (укажите действующий токен доступа и примите условия модели в каталоге)",
        kk: "HTTP {status}: қатынауға тыйым салынған — файл аутентификацияны талап етеді немесе модель жабық (жарамды қатынау токенін көрсетіп, каталогта модель шарттарын қабылдаңыз)",
    },
    Msg {
        id: "download.not_found",
        en: "HTTP {status}: file not found at {url}",
        ru: "HTTP {status}: файл не найден по адресу {url}",
        kk: "HTTP {status}: {url} мекенжайында файл табылмады",
    },
    Msg { id: "download.http_status", en: "HTTP {status}", ru: "HTTP {status}", kk: "HTTP {status}" },
    Msg {
        id: "download.unexpected_status",
        en: "unexpected HTTP status {status}",
        ru: "Неожиданный HTTP-статус {status}",
        kk: "Күтпеген HTTP күйі: {status}",
    },
    Msg {
        id: "download.interrupted",
        en: "download interrupted: {detail}",
        ru: "Загрузка прервана: {detail}",
        kk: "Жүктеп алу үзілді: {detail}",
    },
    Msg {
        id: "download.connection_closed",
        en: "connection closed at {offset} of {total} bytes",
        ru: "Соединение закрыто на {offset} из {total} байт",
        kk: "Байланыс жабылды: {offset} / {total} байт",
    },
    Msg {
        id: "download.disk_filling",
        en: "the server sent a body of unknown size and the disk is filling up: {detail}",
        ru: "Сервер присылает данные неизвестного размера, и диск заполняется: {detail}",
        kk: "Сервер өлшемі белгісіз деректерді жіберуде, диск толып барады: {detail}",
    },
    Msg {
        id: "download.network", en: "{detail}", ru: "Сетевая ошибка: {detail}", kk: "Желі қатесі: {detail}"
    },
    // image input (nano-api vision)
    Msg {
        id: "vision.not_data_url",
        en: "images must be sent as data: URLs (data:image/png;base64,...); Nano does not download images from links",
        ru: "изображения передаются как data: URL (data:image/png;base64,...); Nano не скачивает изображения по ссылкам",
        kk: "суреттер data: URL түрінде жіберіледі (data:image/png;base64,...); Nano суреттерді сілтеме арқылы жүктемейді",
    },
    Msg {
        id: "vision.bad_part",
        en: "an image_url content part needs image_url.url",
        ru: "в части image_url нужно поле image_url.url",
        kk: "image_url бөлігінде image_url.url өрісі қажет",
    },
    Msg {
        id: "vision.bad_base64",
        en: "the image data URL is not valid base64",
        ru: "data URL изображения — некорректный base64",
        kk: "суреттің data URL-і жарамды base64 емес",
    },
    Msg {
        id: "vision.too_large",
        en: "the image is {size_mb} MB; the limit is {max_mb} MB",
        ru: "изображение весит {size_mb} МБ; предел — {max_mb} МБ",
        kk: "сурет көлемі {size_mb} МБ; шегі — {max_mb} МБ",
    },
    Msg {
        id: "vision.unsupported_format",
        en: "unsupported image format: send PNG, JPEG or WebP",
        ru: "неподдерживаемый формат изображения: отправьте PNG, JPEG или WebP",
        kk: "сурет пішімі қолдау көрсетілмейді: PNG, JPEG немесе WebP жіберіңіз",
    },
    Msg {
        id: "vision.undecodable",
        en: "the image could not be decoded: {detail}",
        ru: "не удалось декодировать изображение: {detail}",
        kk: "суретті декодтау мүмкін болмады: {detail}",
    },
    Msg {
        id: "vision.too_many_pixels",
        en: "the image is {width}×{height} pixels; the limit is {max_mp} megapixels",
        ru: "изображение {width}×{height} пикселей; предел — {max_mp} мегапикселей",
        kk: "сурет {width}×{height} пиксель; шегі — {max_mp} мегапиксель",
    },
    Msg {
        id: "vision.too_many_images",
        en: "{count} images in one request; the limit is {max}",
        ru: "в одном запросе {count} изображений; предел — {max}",
        kk: "бір сұрауда {count} сурет; шегі — {max}",
    },
    Msg {
        id: "vision.not_user",
        en: "images are accepted in user messages only",
        ru: "изображения принимаются только в сообщениях пользователя",
        kk: "суреттер тек пайдаланушы хабарламаларында қабылданады",
    },
    Msg {
        id: "vision.with_tools",
        en: "images cannot be combined with tools yet; send the image without tools",
        ru: "изображения пока нельзя сочетать с инструментами; отправьте изображение без инструментов",
        kk: "суреттерді әзірге құралдармен бірге қолдануға болмайды; суретті құралдарсыз жіберіңіз",
    },
    Msg {
        id: "vision.model_without_vision",
        en: "model \"{model}\" does not accept images: it has no vision projector (mmproj); choose a model with vision",
        ru: "модель «{model}» не принимает изображения: у неё нет визуального проектора (mmproj); выберите модель со зрением",
        kk: "«{model}» моделі суреттерді қабылдамайды: оның көру проекторы (mmproj) жоқ; көру мүмкіндігі бар модельді таңдаңыз",
    },
    Msg {
        id: "vision.model_vision_off",
        en: "image input is switched off for model \"{model}\"; turn on Vision for it in Models or choose another model",
        ru: "ввод изображений для модели «{model}» выключен; включите «Зрение» в разделе «Модели» или выберите другую модель",
        kk: "«{model}» моделі үшін сурет енгізу өшірулі; «Модельдер» бөлімінде «Көру» мүмкіндігін қосыңыз немесе басқа модельді таңдаңыз",
    },
    Msg {
        id: "vision.disabled_globally",
        en: "image input is switched off on this server ([vision] enabled = false, or the RAM budget is below 2 GB)",
        ru: "ввод изображений выключен на этом сервере ([vision] enabled = false или бюджет памяти меньше 2 ГБ)",
        kk: "бұл серверде сурет енгізу өшірулі ([vision] enabled = false немесе жад бюджеті 2 ГБ-тан аз)",
    },
    Msg {
        id: "vision.not_loaded_with_projector",
        en: "model \"{model}\" is loaded without its vision projector (see its last error); unload and load it again",
        ru: "модель «{model}» загружена без визуального проектора (см. её последнюю ошибку); выгрузите и загрузите её снова",
        kk: "«{model}» моделі көру проекторынсыз жүктелген (соңғы қатесін қараңыз); оны жадтан шығарып, қайта жүктеңіз",
    },
    Msg {
        id: "vision.no_vision_model",
        en: "no installed model accepts images: link a vision projector (mmproj) to a model or choose one with vision",
        ru: "ни одна установленная модель не принимает изображения: свяжите визуальный проектор (mmproj) с моделью или выберите модель со зрением",
        kk: "орнатылған модельдердің ешқайсысы суретті қабылдамайды: модельге көру проекторын (mmproj) байланыстырыңыз немесе көру мүмкіндігі бар модельді таңдаңыз",
    },
];

/// The message for a reason code (or a `.no_<param>` / `@<param>.<value>` key).
pub fn lookup(key: &str) -> Option<&'static Msg> {
    ALL.iter().find(|m| m.id == key)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(name: &str, templates: &[(&str, &str)], prefix: &str) {
        for (code, en) in templates {
            let key = format!("{prefix}{code}");
            let m = lookup(&key).unwrap_or_else(|| panic!("{name}: no CLI message for `{key}`"));
            assert_eq!(m.en, *en, "{name}: English of `{key}` differs from the server template");
        }
    }

    #[test]
    fn english_matches_the_server_catalogs() {
        check("nano-infer", nano_infer::reasons::TEMPLATES, "");
        check("nano-resources", nano_resources::recommend::FIT_TEMPLATES, "");
        check("nano-resources labels", nano_resources::recommend::PARAM_VALUE_LABELS, "@");
        check("nano-api vision", nano_api::vision::TEMPLATES, "");
    }
}
