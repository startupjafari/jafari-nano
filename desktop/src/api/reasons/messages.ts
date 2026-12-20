import { defineMessages } from '../../shared/lib/i18n';

/*
 * Переводы причин, которые сервер присылает с устойчивым `code` и `params` (docs/platform/ui.md
 * §4, пробел 6). Ключ — код причины, шаблон подставляет `params`; английский шаблон совпадает
 * с английским текстом сервера (так английский интерфейс показывает то же, что и API).
 *
 * Соглашения (их же читает `describe.ts`):
 * - `<code>.no_<param>` — вариант шаблона, когда необязательного параметра нет
 *   (`identify.unknown.no_raw`, `lineage_unmeasured.no_a`);
 * - `@<param>.<value>` — перевод значения параметра из закрытого набора (операция лицензии,
 *   тип накопителя, источник скорости); подставляется вместо значения;
 * - коды `error.*` (текст ошибки сервера целиком в `detail`) не переводятся — показывается
 *   английский текст.
 *
 * Казахский — машинный перевод по docs/i18n/GLOSSARY.md (волна D), нужна вычитка носителем.
 */

/** nano-license `Reason` (вердикты, конфликты комбинаций, проверка имени). */
export const licenseReasonMessages = defineMessages({
  ru: {
    'identify.low_confidence':
      'Лицензия определена как {license} с низкой уверенностью; проверьте файл лицензии.',
    'identify.ambiguous':
      'Признаки лицензии противоречат друг другу ({licenses}); показаны самые строгие условия. Проверьте, какая лицензия действует.',
    'identify.unknown':
      'Нераспознанная лицензия «{raw}»: её условия неизвестны; прочитайте её перед операцией «{op}».',
    'identify.unknown.no_raw':
      'Лицензия отсутствует или неизвестна; её условия неизвестны; проверьте их перед операцией «{op}».',
    'license.agreement':
      '{license} — соглашение с ограничениями использования; используя модель, вы его принимаете.',
    'combination.non_commercial_input':
      'Входная модель «{input}» под лицензией {license} (только некоммерческое использование); результат нельзя использовать коммерчески.',
    'combination.no_improving_other_llms':
      '{license} (входная модель «{input}») запрещает использовать её для улучшения других больших языковых моделей; подтвердите, что «{other}» — из того же семейства или её производная.',
    'combination.share_alike_unknown_input':
      '{license} требует распространять производную модель только под {license}; лицензия входной модели «{input}» неизвестна, поэтому совместимость проверить нельзя.',
    'combination.share_alike_incompatible':
      '{license} требует распространять производную модель под {license} без дополнительных ограничений, но входная модель «{input}» под лицензией {input_license}, от условий которой нельзя отказаться.',
    'combination.share_alike_conflict':
      'Лицензии share-alike {licenses} требуют распространять производную модель каждая под собой; выполнить это одновременно невозможно.',
    'combination.name_prefix_conflict':
      'Имя производной модели должно было бы начинаться одновременно с «{first}» и «{second}».',
    'notice.name_prefix': 'Имя модели «{name}» должно начинаться с «{prefix}».',
    'matrix.missing_row': 'Для этой лицензии условия не заданы.',
    'bsd.variant_unknown':
      '«BSD» без варианта: условия распространения у BSD с 0/2/3/4 пунктами различаются; проверьте файл лицензии.',
    'cc.non_commercial': 'Лицензия CC BY-NC не разрешает коммерческое использование.',
    'cc.sa_distill_unsettled':
      'Не решено, считается ли модель, обученная на выходах этой модели, адаптированным материалом по лицензии ShareAlike; если да, её распространение подпадает под ShareAlike.',
    'openrail.variant_unknown':
      'Общий тег OpenRAIL: точный вариант OpenRAIL (и его ограничения использования) не указан; прочитайте файл лицензии.',
    'llama.no_improving_other_llms':
      'Эта лицензия Llama запрещает использовать модель или её выходы для улучшения других больших языковых моделей; разрешено, только если обучаемая модель — та же версия Llama или её производная.',
    'llama.version_unknown':
      'Лицензия Llama без версии: версии различаются (дистилляция, указание авторства, имена); определите точную версию.',
    'gemma.distribution_terms_unverified':
      'Условия распространения Gemma Terms of Use §3.1 заданы по памяти и не перепроверены для этой версии матрицы; сверьтесь с актуальными условиями.',
    'qwen_research.non_commercial':
      'Qwen RESEARCH LICENSE AGREEMENT даёт права только для некоммерческих целей (исследования или оценки).',
    'tongyi.no_improving_other_llms':
      'Лицензия Tongyi Qianwen запрещает использовать материалы или выходы для улучшения других больших языковых моделей; разрешено, только если обучаемая модель — Tongyi Qianwen или её производная.',
    'tongyi_research.terms_unverified':
      'Лицензия Tongyi Qianwen RESEARCH: условия сверх некоммерческого исследовательского использования не заданы; прочитайте соглашение.',
    'tongyi_research.non_commercial':
      'Лицензия Tongyi Qianwen RESEARCH — только для некоммерческих исследований.',
    'deepseek.distribution_terms_partial':
      'Условия распространения DeepSeek License §4 заданы лишь частично (проверены передача ограничений использования и приложение копии лицензии); размещение модели для третьих лиц тоже считается распространением.',
    'mrl.research_only':
      'Mistral AI Research License разрешает только исследовательское и некоммерческое использование, в том числе некоммерческими организациями.',
    'mrl.derivative_distribution_unverified':
      'Условия распространения производных по Mistral AI Research License заданы не полностью; прочитайте §2 и §4.',
    'falcon.variant_unknown':
      'Лицензии TII Falcon различаются по версиям (например, лицензия Falcon 180B запрещает размещение в виде API без разрешения; формулировки указания авторства разные); прочитайте лицензию модели.',
    'lfm.revenue_threshold':
      'LFM Open License: коммерческие права действуют только для организаций с годовой выручкой менее 10 млн USD; подтвердите соответствие.',
    'lfm.terms_unverified':
      'Условия LFM Open License для производных и распространения заданы не полностью; прочитайте лицензию.',
    '@op.local_use': 'локальное использование',
    '@op.commercial_use': 'коммерческое использование',
    '@op.modify_weights': 'изменение весов',
    '@op.quantize': 'квантование',
    '@op.merge': 'слияние',
    '@op.create_derivative': 'создание производной модели',
    '@op.distill': 'дистилляция',
    '@op.redistribute': 'распространение',
    '@op.redistribute_derivative': 'распространение производной модели',
  },
  en: {
    'identify.low_confidence':
      'The license was identified as {license} with low confidence; check the license file.',
    'identify.ambiguous':
      'License signals disagree ({licenses}); the most restrictive terms are shown. Check which license applies.',
    'identify.unknown': 'Unrecognized license "{raw}": its terms are unknown; read it before {op}.',
    'identify.unknown.no_raw':
      'The license is missing or unknown; its terms are unknown; check before {op}.',
    'license.agreement':
      '{license} is an agreement with use restrictions; using the model means accepting it.',
    'combination.non_commercial_input':
      'Input "{input}" is under {license} (non-commercial only); the combined result cannot be used commercially.',
    'combination.no_improving_other_llms':
      '{license} (input "{input}") forbids using it to improve any other large language model; confirm that "{other}" is the same model family or a derivative of it.',
    'combination.share_alike_unknown_input':
      '{license} requires the derived model to be shared under {license} only; the license of input "{input}" is unknown, so compatibility cannot be checked.',
    'combination.share_alike_incompatible':
      '{license} requires the derived model to be shared under {license} without additional restrictions, but input "{input}" is under {input_license}, whose terms cannot be dropped.',
    'combination.share_alike_conflict':
      'Share-alike licenses {licenses} each require the derived model to be shared under themselves; both cannot hold.',
    'combination.name_prefix_conflict':
      'The derived model\'s name would have to begin with both "{first}" and "{second}".',
    'notice.name_prefix': 'The model name "{name}" must begin with "{prefix}".',
    'matrix.missing_row': 'No terms encoded for this license.',
    'bsd.variant_unknown':
      '"BSD" without a variant: redistribution conditions differ between 0/2/3/4-clause BSD; check the license file.',
    'cc.non_commercial': 'The CC BY-NC license does not permit commercial use.',
    'cc.sa_distill_unsettled':
      "Whether a model trained on this model's outputs is Adapted Material under a ShareAlike license is unsettled; if it is, sharing it triggers ShareAlike.",
    'openrail.variant_unknown':
      'Generic OpenRAIL tag: the exact OpenRAIL variant (and its use restrictions) is not named; read the license file.',
    'llama.no_improving_other_llms':
      'This Llama license forbids using the model or its outputs to improve any other large language model; allowed only if the trained model is the same Llama version or a derivative of it.',
    'llama.version_unknown':
      'Llama license without a version: versions differ (distillation, attribution, naming); identify the exact version.',
    'gemma.distribution_terms_unverified':
      'Gemma Terms of Use §3.1 distribution conditions are encoded from memory and were not re-verified for this matrix version; check the current terms.',
    'qwen_research.non_commercial':
      'The Qwen RESEARCH LICENSE AGREEMENT grants rights for non-commercial (research or evaluation) purposes only.',
    'tongyi.no_improving_other_llms':
      'The Tongyi Qianwen license forbids using the materials or outputs to improve any other large language model; allowed only if the trained model is Tongyi Qianwen or a derivative of it.',
    'tongyi_research.terms_unverified':
      'Tongyi Qianwen RESEARCH license: terms beyond non-commercial research use are not encoded; read the agreement.',
    'tongyi_research.non_commercial':
      'The Tongyi Qianwen RESEARCH license is for non-commercial research use.',
    'deepseek.distribution_terms_partial':
      'DeepSeek License §4 distribution conditions are only partly encoded (use-restriction flow-down and license copy verified); hosting the model for third parties also counts as distribution.',
    'mrl.research_only':
      'The Mistral AI Research License permits only research, non-profit and non-commercial use.',
    'mrl.derivative_distribution_unverified':
      'Distribution terms for derivatives under the Mistral AI Research License are not fully encoded; read §2 and §4.',
    'falcon.variant_unknown':
      "TII Falcon licenses differ by version (e.g. the Falcon 180B license forbids hosting as an API without permission; attribution wording varies); read the model's license.",
    'lfm.revenue_threshold':
      'LFM Open License: commercial rights apply only to entities below USD 10M annual revenue; confirm eligibility.',
    'lfm.terms_unverified':
      'LFM Open License terms for derivatives and redistribution are not fully encoded; read the license.',
    '@op.local_use': 'local use',
    '@op.commercial_use': 'commercial use',
    '@op.modify_weights': 'modifying weights',
    '@op.quantize': 'quantization',
    '@op.merge': 'merging',
    '@op.create_derivative': 'creating a derivative model',
    '@op.distill': 'distillation',
    '@op.redistribute': 'redistribution',
    '@op.redistribute_derivative': 'redistributing a derivative model',
  },
  kk: {
    'identify.low_confidence':
      'Лицензия {license} ретінде төмен сенімділікпен анықталды; лицензия файлын тексеріңіз.',
    'identify.ambiguous':
      'Лицензия белгілері бір-біріне қайшы ({licenses}); ең қатаң шарттар көрсетілген. Қай лицензия қолданылатынын тексеріңіз.',
    'identify.unknown':
      'Танылмаған лицензия «{raw}»: оның шарттары белгісіз; «{op}» алдында оны оқып шығыңыз.',
    'identify.unknown.no_raw':
      'Лицензия жоқ немесе белгісіз; оның шарттары белгісіз; «{op}» алдында тексеріңіз.',
    'license.agreement':
      '{license} — пайдалану шектеулері бар келісім; модельді пайдалану оны қабылдауды білдіреді.',
    'combination.non_commercial_input':
      '«{input}» кіріс моделі {license} лицензиясымен (тек коммерциялық емес пайдалану); біріктірілген нәтижені коммерциялық мақсатта пайдалануға болмайды.',
    'combination.no_improving_other_llms':
      '{license} («{input}» кіріс моделі) оны басқа үлкен тілдік модельдерді жақсартуға пайдалануға тыйым салады; «{other}» сол модельдер тобынан немесе оның туындысы екенін растаңыз.',
    'combination.share_alike_unknown_input':
      '{license} туынды модельді тек {license} лицензиясымен таратуды талап етеді; «{input}» кіріс моделінің лицензиясы белгісіз, сондықтан үйлесімділікті тексеру мүмкін емес.',
    'combination.share_alike_incompatible':
      '{license} туынды модельді қосымша шектеулерсіз {license} лицензиясымен таратуды талап етеді, бірақ «{input}» кіріс моделі {input_license} лицензиясымен, оның шарттарынан бас тартуға болмайды.',
    'combination.share_alike_conflict':
      '{licenses} share-alike лицензияларының әрқайсысы туынды модельді өз шарттарымен таратуды талап етеді; екеуін бірдей орындау мүмкін емес.',
    'combination.name_prefix_conflict':
      'Туынды модельдің атауы бір мезгілде «{first}» және «{second}» деп басталуы керек болар еді.',
    'notice.name_prefix': '«{name}» модель атауы «{prefix}» деп басталуы керек.',
    'matrix.missing_row': 'Бұл лицензия үшін шарттар енгізілмеген.',
    'bsd.variant_unknown':
      'Нұсқасы көрсетілмеген «BSD»: 0/2/3/4 тармақты BSD-де тарату шарттары әртүрлі; лицензия файлын тексеріңіз.',
    'cc.non_commercial': 'CC BY-NC лицензиясы коммерциялық пайдалануға рұқсат бермейді.',
    'cc.sa_distill_unsettled':
      'Осы модельдің шығыстарымен оқытылған модель ShareAlike лицензиясы бойынша бейімделген материал болып саналатыны анықталмаған; егер солай болса, оны тарату ShareAlike шартына бағынады.',
    'openrail.variant_unknown':
      'Жалпы OpenRAIL тегі: OpenRAIL-дің нақты нұсқасы (және оның пайдалану шектеулері) көрсетілмеген; лицензия файлын оқыңыз.',
    'llama.no_improving_other_llms':
      'Бұл Llama лицензиясы модельді немесе оның шығыстарын басқа үлкен тілдік модельдерді жақсартуға пайдалануға тыйым салады; оқытылатын модель Llama-ның сол нұсқасы немесе оның туындысы болса ғана рұқсат етіледі.',
    'llama.version_unknown':
      'Нұсқасы жоқ Llama лицензиясы: нұсқалар әртүрлі (дистилляция, авторлықты көрсету, атаулар); нақты нұсқасын анықтаңыз.',
    'gemma.distribution_terms_unverified':
      'Gemma Terms of Use §3.1 тарату шарттары жадтан енгізілген және матрицаның осы нұсқасы үшін қайта тексерілмеген; қолданыстағы шарттарды тексеріңіз.',
    'qwen_research.non_commercial':
      'Qwen RESEARCH LICENSE AGREEMENT құқықтарды тек коммерциялық емес мақсаттарға (зерттеу немесе бағалау) береді.',
    'tongyi.no_improving_other_llms':
      'Tongyi Qianwen лицензиясы материалдарды немесе шығыстарды басқа үлкен тілдік модельдерді жақсартуға пайдалануға тыйым салады; оқытылатын модель Tongyi Qianwen немесе оның туындысы болса ғана рұқсат етіледі.',
    'tongyi_research.terms_unverified':
      'Tongyi Qianwen RESEARCH лицензиясы: коммерциялық емес зерттеу мақсатынан тыс шарттар енгізілмеген; келісімді оқыңыз.',
    'tongyi_research.non_commercial':
      'Tongyi Qianwen RESEARCH лицензиясы тек коммерциялық емес зерттеуге арналған.',
    'deepseek.distribution_terms_partial':
      'DeepSeek License §4 тарату шарттары ішінара ғана енгізілген (пайдалану шектеулерін беру және лицензия көшірмесі тексерілген); модельді үшінші тұлғалар үшін орналастыру да тарату болып саналады.',
    'mrl.research_only':
      'Mistral AI Research License тек зерттеуге және коммерциялық емес пайдалануға, соның ішінде коммерциялық емес ұйымдарға рұқсат береді.',
    'mrl.derivative_distribution_unverified':
      'Mistral AI Research License бойынша туындыларды тарату шарттары толық енгізілмеген; §2 және §4 оқыңыз.',
    'falcon.variant_unknown':
      'TII Falcon лицензиялары нұсқа бойынша әртүрлі (мысалы, Falcon 180B лицензиясы рұқсатсыз API ретінде орналастыруға тыйым салады; авторлықты көрсету мәтіні әртүрлі); модель лицензиясын оқыңыз.',
    'lfm.revenue_threshold':
      'LFM Open License: коммерциялық құқықтар тек жылдық табысы 10 млн USD-ден төмен ұйымдарға қолданылады; сәйкестікті растаңыз.',
    'lfm.terms_unverified':
      'LFM Open License-тің туындылар мен тарату шарттары толық енгізілмеген; лицензияны оқыңыз.',
    '@op.local_use': 'жергілікті пайдалану',
    '@op.commercial_use': 'коммерциялық пайдалану',
    '@op.modify_weights': 'салмақтарды өзгерту',
    '@op.quantize': 'кванттау',
    '@op.merge': 'біріктіру',
    '@op.create_derivative': 'туынды модель жасау',
    '@op.distill': 'дистилляция',
    '@op.redistribute': 'тарату',
    '@op.redistribute_derivative': 'туынды модельді тарату',
  },
});

/** nano-fusion `Issue` (блокеры и предупреждения анализа) и `Suggestion.reason_code`. */
export const fusionReasonMessages = defineMessages({
  ru: {
    architecture_mismatch: 'Архитектуры различаются: {architectures} / model_type {model_types}',
    architecture_unknown: 'В config.json не указана архитектура',
    dimension_mismatch: '{key} различается: {values}',
    tensor_set_mismatch:
      'Имена или формы тензоров различаются: недостаёт по моделям {missing}, лишних по моделям {extra}, несовпадений формы: {shape_mismatches} (например, {examples})',
    layer_structure_mismatch:
      'Тензоры слоёв различаются именами или формами; блоки нельзя сложить стопкой',
    mixed_dtypes:
      'Входные модели хранят типы {dtypes}; вычисления идут в f32, результат — в типе опорной модели',
    tokenizer_specials_differ:
      '{a} и {b} имеют общий словарь и слияния, но различаются добавленными/специальными токенами; результат получает токенизатор выбранного донора',
    tokenizer_incompatible:
      '{a} и {b} используют разные словари: строки эмбеддингов означают разные токены',
    tokenizer_unverifiable: 'Нельзя сравнить токенизаторы {a} и {b} ({a_note} / {b_note})',
    special_token_ids_differ:
      'В config {key} различается: {values}; результат получает id донора токенизатора',
    distant_weights:
      '{a} и {b}: взвешенный косинус {cosine} — родственные, но далёкие; оцените результат',
    unrelated_weights:
      '{a} и {b}: взвешенный косинус {cosine} (< {threshold}) — это не дообучения одной базы; усреднение независимо обученных весов разрушает обе модели',
    lineage_unmeasured: '{a} и {b}: нет сравнимых ненулевых тензоров',
    'lineage_unmeasured.no_a': 'Сходство весов не измерялось',
    lineage_contradiction: '{a}/{b}: карточка заявляет связь с базой, которой не видно по весам',
    no_base:
      'Методам на векторах задач (Task Arithmetic, TIES, DARE) нужна указанная базовая модель',
    slerp_needs_two: 'SLERP интерполирует ровно две модели, получено {count}',
    passthrough_unrelated:
      'Наложение слоёв несвязанных моделей структурно возможно, но их скрытые состояния не согласованы; без оценки и дообучения ждите сломанную модель',
    'suggestion.knowledge_distillation.logit':
      'Веса нельзя слить; перенесите поведение {teacher} в {student} обучением на его распределениях токенов (нужны обучение и данные; nano-fusion этого не делает)',
    'suggestion.knowledge_distillation.sequence_level':
      'Веса нельзя слить; перенесите поведение {teacher} в {student} обучением на сгенерированном им тексте (словари различаются) (нужны обучение и данные; nano-fusion этого не делает)',
    'suggestion.mixture_of_experts':
      'Архитектура и токенизатор совпадают, но веса не связаны: оставьте MLP каждой модели экспертами за маршрутизатором, обученным на данных (внимание и эмбеддинги — от одного донора); нужно обучение',
    'suggestion.layer_stacking':
      'Passthrough (frankenmerge) структурно возможен, но из-за несогласованных скрытых состояний без дообучения он вряд ли сработает; только с оценкой',
    'suggestion.not_possible.not_language_models':
      'Не все входные модели — языковые модели с известной архитектурой; ни слияние весов, ни дистилляцию нельзя настроить автоматически',
    'suggestion.not_possible.no_method': 'Ни один метод слияния не подходит для этих моделей',
  },
  en: {
    architecture_mismatch: 'architectures differ: {architectures} / model_type {model_types}',
    architecture_unknown: 'config.json declares no architecture',
    dimension_mismatch: '{key} differs: {values}',
    tensor_set_mismatch:
      'tensor names/shapes differ: missing per model {missing}, extra per model {extra}, {shape_mismatches} shape mismatches (e.g. {examples})',
    layer_structure_mismatch:
      'per-layer tensors differ in names or shapes; blocks cannot be stacked',
    mixed_dtypes:
      'inputs store {dtypes}; arithmetic runs in f32 and the output uses the reference dtype',
    tokenizer_specials_differ:
      '{a} and {b} share vocabulary and merges but differ in added/special tokens; the output takes the tokenizer of the chosen donor',
    tokenizer_incompatible:
      '{a} and {b} use different vocabularies: embedding rows mean different tokens',
    tokenizer_unverifiable: 'cannot compare tokenizers of {a} and {b} ({a_note} / {b_note})',
    special_token_ids_differ:
      "config {key} differs: {values}; the output takes the tokenizer donor's ids",
    distant_weights:
      '{a} and {b}: weighted cosine {cosine} — related but far apart; evaluate the result',
    unrelated_weights:
      '{a} and {b}: weighted cosine {cosine} (< {threshold}) — not fine-tunes of one base; averaging independently trained weights destroys both models',
    lineage_unmeasured: '{a} and {b}: no comparable non-zero tensors',
    'lineage_unmeasured.no_a': 'weight similarity was not measured',
    lineage_contradiction: '{a}/{b}: the card declares a base link the weights do not show',
    no_base: 'task-vector methods (Task Arithmetic, TIES, DARE) need a designated base model',
    slerp_needs_two: 'SLERP interpolates exactly two models, got {count}',
    passthrough_unrelated:
      'layer stacking of unrelated models is structurally possible but its hidden states are not aligned; expect a broken model unless evaluated and healed by training',
    'suggestion.knowledge_distillation.logit':
      "weights cannot be merged; transfer {teacher}'s behaviour to {student} by training on its token distributions (needs a training run and data; not done by nano-fusion)",
    'suggestion.knowledge_distillation.sequence_level':
      "weights cannot be merged; transfer {teacher}'s behaviour to {student} by training on its generated text (vocabularies differ) (needs a training run and data; not done by nano-fusion)",
    'suggestion.mixture_of_experts':
      "same architecture and tokenizer but unrelated weights: keep each model's MLPs as experts behind a router trained on data (and attention/embeddings from one donor); needs training",
    'suggestion.layer_stacking':
      'a passthrough (frankenmerge) is structurally possible but unaligned hidden states make it unlikely to work without healing; only with an evaluation',
    'suggestion.not_possible.not_language_models':
      'the inputs are not all language models with known architectures; neither weight merging nor distillation can be set up automatically',
    'suggestion.not_possible.no_method': 'no merge method applies to these inputs',
  },
  kk: {
    architecture_mismatch: 'Архитектуралар әртүрлі: {architectures} / model_type {model_types}',
    architecture_unknown: 'config.json ішінде архитектура көрсетілмеген',
    dimension_mismatch: '{key} әртүрлі: {values}',
    tensor_set_mismatch:
      'Тензорлардың атаулары немесе пішіндері әртүрлі: модельдер бойынша жетіспейтіні {missing}, артығы {extra}, пішін сәйкессіздігі: {shape_mismatches} (мысалы, {examples})',
    layer_structure_mismatch:
      'Қабат тензорларының атаулары немесе пішіндері әртүрлі; блоктарды бірінің үстіне бірін қоюға болмайды',
    mixed_dtypes:
      'Кіріс модельдер {dtypes} типтерін сақтайды; есептеу f32-де жүреді, нәтиже тірек модельдің типінде болады',
    tokenizer_specials_differ:
      '{a} мен {b} сөздігі мен біріктірулері ортақ, бірақ қосылған/арнайы токендері әртүрлі; нәтиже таңдалған донордың токенизаторын алады',
    tokenizer_incompatible:
      '{a} мен {b} әртүрлі сөздіктерді пайдаланады: эмбеддинг жолдары әртүрлі токендерді білдіреді',
    tokenizer_unverifiable:
      '{a} мен {b} токенизаторларын салыстыру мүмкін емес ({a_note} / {b_note})',
    special_token_ids_differ:
      'config ішіндегі {key} әртүрлі: {values}; нәтиже токенизатор донорының id-лерін алады',
    distant_weights:
      '{a} мен {b}: салмақталған косинус {cosine} — туыс, бірақ алыс; нәтижені бағалаңыз',
    unrelated_weights:
      '{a} мен {b}: салмақталған косинус {cosine} (< {threshold}) — бір негізден оқытылған модельдер емес; тәуелсіз оқытылған салмақтарды орташалау екі модельді де бұзады',
    lineage_unmeasured: '{a} мен {b}: салыстыруға болатын нөлдік емес тензорлар жоқ',
    'lineage_unmeasured.no_a': 'Салмақтардың ұқсастығы өлшенбеді',
    lineage_contradiction:
      '{a}/{b}: карточкада салмақтарда көрінбейтін негізгі модельмен байланыс көрсетілген',
    no_base:
      'Тапсырма векторларына негізделген әдістерге (Task Arithmetic, TIES, DARE) көрсетілген негізгі модель қажет',
    slerp_needs_two: 'SLERP дәл екі модельді интерполяциялайды, берілгені: {count}',
    passthrough_unrelated:
      'Байланыссыз модельдердің қабаттарын қабаттау құрылымдық тұрғыдан мүмкін, бірақ олардың жасырын күйлері сәйкес емес; бағалау мен қосымша оқытусыз бұзылған модель күтіңіз',
    'suggestion.knowledge_distillation.logit':
      'Салмақтарды біріктіру мүмкін емес; {teacher} мінез-құлқын {student} моделіне оның токен үлестірімдерімен оқыту арқылы көшіріңіз (оқыту мен деректер қажет; nano-fusion мұны жасамайды)',
    'suggestion.knowledge_distillation.sequence_level':
      'Салмақтарды біріктіру мүмкін емес; {teacher} мінез-құлқын {student} моделіне ол генерациялаған мәтінмен оқыту арқылы көшіріңіз (сөздіктер әртүрлі) (оқыту мен деректер қажет; nano-fusion мұны жасамайды)',
    'suggestion.mixture_of_experts':
      'Архитектура мен токенизатор бірдей, бірақ салмақтар байланыссыз: әр модельдің MLP-ін деректермен оқытылған маршрутизатордың артындағы эксперт ретінде қалдырыңыз (зейін мен эмбеддингтер — бір донордан); оқыту қажет',
    'suggestion.layer_stacking':
      'Passthrough (frankenmerge) құрылымдық тұрғыдан мүмкін, бірақ сәйкес емес жасырын күйлер салдарынан қосымша оқытусыз сәтті болуы екіталай; тек бағалаумен',
    'suggestion.not_possible.not_language_models':
      'Барлық кіріс модельдер белгілі архитектурасы бар тілдік модель емес; салмақтарды біріктіруді де, дистилляцияны да автоматты түрде баптау мүмкін емес',
    'suggestion.not_possible.no_method':
      'Бұл модельдерге біріктірудің бірде-бір әдісі сәйкес келмейді',
  },
});

/** nano-core `CompatibilityReport.blocker_details` / `warning_details` (коды compat.*, device.*, jng.*). */
export const compatReasonMessages = defineMessages({
  ru: {
    'compat.format_unsupported': 'Формат {format} не поддерживается llama-server (только GGUF)',
    'compat.file_missing': 'Файл {path} отсутствует',
    'compat.endpoint_needs_provider': 'Модели-эндпоинты обслуживает бэкенд провайдера',
    'compat.architecture_unknown':
      'Архитектура неизвестна (нет метаданных GGUF); поддержка рантаймом не проверена',
    'compat.context_exceeds_trained': 'Контекст {context} больше обученного контекста {trained}',
    'compat.threads_exceed_cores':
      'Потоков {threads} > физических ядер {cores} (TD-014: на SMT-соседях медленнее)',
    'compat.ram_limit_not_enforced':
      'ram_limit_bytes этим бэкендом не применяется (используйте ограничение cgroup/контейнера)',
    'compat.license_needs_acceptance': 'Лицензия «{license}» требует явного принятия (TD-004)',
    'compat.no_tokenizer': 'В метаданных модели нет токенизатора',
    'compat.insufficient_ram':
      'Недостаточно RAM: нужно ~{needed_mib} МиБ, доступно {available_mib} МиБ',
    'compat.ram_over_80_percent': 'Модель займёт более 80% доступной RAM',
    'compat.memory_estimated': 'Память — оценка по метаданным; уточнится после первой загрузки',
    'compat.mock_insufficient_ram': 'Недостаточно RAM (mock)',
    'compat.wrong_provider':
      'Модель принадлежит провайдеру «{provider}», а не «{backend_provider}»',
    'compat.local_needs_llama_server': 'Локальные файлы обслуживает llama-server',
    'compat.remote_disabled': 'Удалённые провайдеры отключены (inference.allow_remote = false)',
    'compat.remote_leaves_machine':
      'Удалённый провайдер: запросы уходят с этого компьютера; запрос тоже должен разрешать удалённое выполнение',
    'compat.external_memory_unaccounted': 'Внешний локальный сервер: его память Nano не учитывает',
    'compat.exceeds_ram_budget':
      'Превышает бюджет RAM профиля: нужно ~{needed_mib} МиБ, бюджет {budget_mib} МиБ',
    'compat.license_not_accepted':
      'Модель «{model}» под лицензией «{license}», которую нужно явно принять (jafari-nano models accept-license {model})',
    'compat.runtime_disabled':
      'Модели {format} работают на рантайме Jafari, который здесь отключён; llama-server нужен GGUF',
    'compat.estimate_weights_only': 'Оценка памяти — только размер сохранённых весов',
    'compat.no_chat_template': 'Нет шаблона чата: только completion (отправляйте `prompt`)',
    'compat.chat_unavailable': 'Чат недоступен: {error}; completion работает',
    'compat.context_capped': 'Контекст ограничен {positions} позициями модели',
    'compat.not_runnable': 'Не запускается на рантайме Jafari: {error}',
    'compat.cpu_only_runtime': 'Рантайм Jafari работает только на CPU; GPU не используется',
    'device.no_gpu': 'GPU не обнаружен; используется CPU',
    'device.cpu_only_build': 'GPU обнаружен, но сборка рантайма только для CPU; используется CPU',
    'device.gpu_api_unsupported':
      'Обнаруженные API GPU не поддерживаются сборкой рантайма; используется CPU',
    'device.vram_too_small':
      'У GPU {index} ({name}) слишком мал бюджет VRAM ({budget_mib} МиБ) даже для одного слоя; используется CPU',
    'device.gpu_untested': 'Путь выгрузки на GPU в этой сборке Nano не проверен на железе',
    'device.partial_offload': 'Частичная выгрузка: {layers}/{total} слоёв на GPU',
    'jng.native_kernels':
      'Веса .jng в RAM ≈ {ram_mib} МиБ (файл {file_mib} МиБ, {bits} бит/параметр): {count} матриц работают нативно на ядрах int4/int8 ({formats})',
    'jng.decoded_at_load':
      '{count} матриц декодируются в {formats} при загрузке ({mib} МиБ; кодеки {codecs})',
    'jng.decoded_to_floats':
      'Веса .jng в RAM ≈ {ram_mib} МиБ (файл {file_mib} МиБ, {bits} бит/параметр): кодеки {codecs} при загрузке декодируются в числа с плавающей точкой ({formats}) — без экономии памяти относительно исходной модели',
    'jng.float_weights':
      'Веса .jng в RAM ≈ {ram_mib} МиБ (файл {file_mib} МиБ, {bits} бит/параметр): веса читаются как числа с плавающей точкой (bf16/f32), как у исходной модели',
  },
  en: {
    'compat.format_unsupported': 'format {format} is not supported by llama-server (GGUF only)',
    'compat.file_missing': 'file {path} is missing',
    'compat.endpoint_needs_provider': 'endpoint models are served by a provider backend',
    'compat.architecture_unknown':
      'architecture unknown (no GGUF metadata); runtime support not checked',
    'compat.context_exceeds_trained': 'context {context} exceeds the trained context {trained}',
    'compat.threads_exceed_cores':
      '{threads} threads > {cores} physical cores (TD-014: slower on SMT siblings)',
    'compat.ram_limit_not_enforced':
      'ram_limit_bytes is not enforced by this backend (use a cgroup/container limit)',
    'compat.license_needs_acceptance': 'license `{license}` requires explicit acceptance (TD-004)',
    'compat.no_tokenizer': 'model metadata has no tokenizer',
    'compat.insufficient_ram':
      'insufficient RAM: needs ~{needed_mib} MiB, {available_mib} MiB available',
    'compat.ram_over_80_percent': 'model would use more than 80% of available RAM',
    'compat.memory_estimated': 'memory is an estimate from metadata; refined after the first load',
    'compat.mock_insufficient_ram': 'insufficient RAM (mock)',
    'compat.wrong_provider': 'model belongs to provider `{provider}`, not `{backend_provider}`',
    'compat.local_needs_llama_server': 'local files are served by llama-server',
    'compat.remote_disabled': 'remote providers are disabled (inference.allow_remote = false)',
    'compat.remote_leaves_machine':
      'remote provider: requests leave this machine; the request must also allow remote',
    'compat.external_memory_unaccounted':
      'external local server: its memory is not accounted by Nano',
    'compat.exceeds_ram_budget':
      'exceeds the profile RAM budget: needs ~{needed_mib} MiB, budget {budget_mib} MiB',
    'compat.license_not_accepted':
      'permission denied: model `{model}` is under `{license}`, which requires explicit acceptance (jafari-nano models accept-license {model})',
    'compat.runtime_disabled':
      '{format} models run on the Jafari runtime, which is disabled here; llama-server needs GGUF',
    'compat.estimate_weights_only': 'memory estimate is the size of the stored weights only',
    'compat.no_chat_template': 'no chat template: completion only (send `prompt`)',
    'compat.chat_unavailable': 'chat unavailable: {error}; completion works',
    'compat.context_capped': "context capped at the model's {positions} positions",
    'compat.not_runnable': 'not runnable on the Jafari runtime: {error}',
    'compat.cpu_only_runtime': 'the Jafari runtime is CPU-only; the GPU is not used',
    'device.no_gpu': 'no GPU detected; using CPU',
    'device.cpu_only_build': 'GPU detected but the runtime build is CPU-only; using CPU',
    'device.gpu_api_unsupported':
      'detected GPU APIs are not supported by the runtime build; using CPU',
    'device.vram_too_small':
      'GPU {index} ({name}) has too little VRAM budget ({budget_mib} MiB) for any layer; using CPU',
    'device.gpu_untested': 'GPU offload path is not hardware-tested in this build of Nano',
    'device.partial_offload': 'partial offload: {layers}/{total} layers on GPU',
    'jng.native_kernels':
      '.jng weights in RAM ≈ {ram_mib} MiB (file {file_mib} MiB, {bits} bits/param): {count} matrices run natively on the int4/int8 kernels ({formats})',
    'jng.decoded_at_load':
      '{count} matrices are decoded to {formats} at load ({mib} MiB; codecs {codecs})',
    'jng.decoded_to_floats':
      '.jng weights in RAM ≈ {ram_mib} MiB (file {file_mib} MiB, {bits} bits/param): codecs {codecs} are decoded to floats ({formats}) at load — no memory saving over the source model',
    'jng.float_weights':
      '.jng weights in RAM ≈ {ram_mib} MiB (file {file_mib} MiB, {bits} bits/param): weights are read as floats (bf16/f32), like the source model',
  },
  kk: {
    'compat.format_unsupported': '{format} пішімін llama-server қолдамайды (тек GGUF)',
    'compat.file_missing': '{path} файлы жоқ',
    'compat.endpoint_needs_provider': 'Эндпоинт модельдеріне провайдер бэкенді қызмет көрсетеді',
    'compat.architecture_unknown':
      'Архитектура белгісіз (GGUF метадеректері жоқ); орындау ортасының қолдауы тексерілмеген',
    'compat.context_exceeds_trained': '{context} контексті оқытылған {trained} контекстінен үлкен',
    'compat.threads_exceed_cores':
      'Ағындар {threads} > физикалық ядролар {cores} (TD-014: SMT көршілерінде баяуырақ)',
    'compat.ram_limit_not_enforced':
      'ram_limit_bytes бұл бэкендте қолданылмайды (cgroup/контейнер шектеуін пайдаланыңыз)',
    'compat.license_needs_acceptance':
      '«{license}» лицензиясы анық қабылдауды талап етеді (TD-004)',
    'compat.no_tokenizer': 'Модель метадеректерінде токенизатор жоқ',
    'compat.insufficient_ram':
      'RAM жеткіліксіз: ~{needed_mib} МиБ қажет, {available_mib} МиБ қолжетімді',
    'compat.ram_over_80_percent': 'Модель қолжетімді RAM-ның 80%-ынан астамын алады',
    'compat.memory_estimated':
      'Жад — метадеректер бойынша бағалау; алғашқы жадқа жүктеуден кейін нақтыланады',
    'compat.mock_insufficient_ram': 'RAM жеткіліксіз (mock)',
    'compat.wrong_provider': 'Модель «{backend_provider}» емес, «{provider}» провайдеріне тиесілі',
    'compat.local_needs_llama_server': 'Жергілікті файлдарға llama-server қызмет көрсетеді',
    'compat.remote_disabled': 'Қашықтағы провайдерлер өшірілген (inference.allow_remote = false)',
    'compat.remote_leaves_machine':
      'Қашықтағы провайдер: сұраулар осы компьютерден шығады; сұрау да қашықтан орындауға рұқсат беруі керек',
    'compat.external_memory_unaccounted':
      'Сыртқы жергілікті сервер: оның жадын Nano есепке алмайды',
    'compat.exceeds_ram_budget':
      'Профильдің RAM бюджетінен асады: ~{needed_mib} МиБ қажет, бюджет {budget_mib} МиБ',
    'compat.license_not_accepted':
      '«{model}» моделі «{license}» лицензиясымен, оны анық қабылдау қажет (jafari-nano models accept-license {model})',
    'compat.runtime_disabled':
      '{format} модельдері Jafari орындау ортасында жұмыс істейді, ол мұнда өшірілген; llama-server үшін GGUF қажет',
    'compat.estimate_weights_only': 'Жадты бағалау — тек сақталған салмақтардың өлшемі',
    'compat.no_chat_template': 'Чат үлгісі жоқ: тек completion (`prompt` жіберіңіз)',
    'compat.chat_unavailable': 'Чат қолжетімсіз: {error}; completion жұмыс істейді',
    'compat.context_capped': 'Контекст модельдің {positions} позициясымен шектелген',
    'compat.not_runnable': 'Jafari орындау ортасында іске қосылмайды: {error}',
    'compat.cpu_only_runtime':
      'Jafari орындау ортасы тек CPU-да жұмыс істейді; GPU пайдаланылмайды',
    'device.no_gpu': 'GPU табылмады; CPU пайдаланылады',
    'device.cpu_only_build':
      'GPU табылды, бірақ орындау ортасының жинағы тек CPU-ға арналған; CPU пайдаланылады',
    'device.gpu_api_unsupported':
      'Табылған GPU API-лерін орындау ортасының жинағы қолдамайды; CPU пайдаланылады',
    'device.vram_too_small':
      'GPU {index} ({name}) VRAM бюджеті ({budget_mib} МиБ) бір қабатқа да жетпейді; CPU пайдаланылады',
    'device.gpu_untested': 'Nano-ның бұл жинағында GPU-ға жүктеу жолы жабдықта тексерілмеген',
    'device.partial_offload': 'Ішінара жүктеу: GPU-да {layers}/{total} қабат',
    'jng.native_kernels':
      'RAM-дағы .jng салмақтары ≈ {ram_mib} МиБ (файл {file_mib} МиБ, {bits} бит/параметр): {count} матрица int4/int8 ядроларында тікелей жұмыс істейді ({formats})',
    'jng.decoded_at_load':
      '{count} матрица жадқа жүктеу кезінде {formats} пішіміне декодталады ({mib} МиБ; кодектер {codecs})',
    'jng.decoded_to_floats':
      'RAM-дағы .jng салмақтары ≈ {ram_mib} МиБ (файл {file_mib} МиБ, {bits} бит/параметр): {codecs} кодектері жадқа жүктеу кезінде қалқымалы нүктелі сандарға ({formats}) декодталады — бастапқы модельмен салыстырғанда жад үнемделмейді',
    'jng.float_weights':
      'RAM-дағы .jng салмақтары ≈ {ram_mib} МиБ (файл {file_mib} МиБ, {bits} бит/параметр): салмақтар бастапқы модельдегідей қалқымалы нүктелі сандар (bf16/f32) ретінде оқылады',
  },
});

/** nano-resources `Recommendation.fit_reason_code` / `offload_warning_code`. */
export const fitReasonMessages = defineMessages({
  ru: {
    'fit.ram_unknown': 'Объём RAM в этой системе неизвестен; задайте бюджет памяти явно',
    'fit.in_ram':
      'Веса {weights_gib} ГиБ + KV на {context} токенов и буферы {other_gib} ГиБ помещаются в {usable_gib} ГиБ доступной RAM',
    'fit.cannot_run_overhead':
      'Даже без весов KV на {context} токенов и буферам нужно {other_gib} ГиБ из {usable_gib} ГиБ доступной RAM',
    'fit.cannot_run_streaming.dense':
      'Веса {weights_gib} ГиБ не помещаются в {usable_gib} ГиБ доступной RAM; чтение их с {storage} {disk_mbps} МБ/с ({rate_source}) заняло бы ~{seconds_per_token} с на токен (плотная модель: каждый токен читает все веса, они больше страничного кэша, поэтому из кэша почти ничего не берётся)',
    'fit.cannot_run_streaming.moe':
      'Веса {weights_gib} ГиБ не помещаются в {usable_gib} ГиБ доступной RAM; чтение их с {storage} {disk_mbps} МБ/с ({rate_source}) заняло бы ~{seconds_per_token} с на токен (MoE: на токен читается {active_pct} % весов, ~{cache_pct} % из них — из страничного кэша)',
    'fit.offload':
      'Веса {weights_gib} ГиБ больше {usable_gib} ГиБ доступной RAM; они отображаются в память и перечитываются с диска',
    'offload.dense':
      'Предупреждение о производительности: веса читаются с {storage} {disk_mbps} МБ/с ({rate_source}); оценка ≤ {tps} токенов/с (плотная модель: каждый токен читает все веса, они больше страничного кэша, поэтому из кэша почти ничего не берётся). Меньшая точность или больше RAM устранят это',
    'offload.moe':
      'Предупреждение о производительности: веса читаются с {storage} {disk_mbps} МБ/с ({rate_source}); оценка ≤ {tps} токенов/с (MoE: на токен читается {active_pct} % весов, ~{cache_pct} % из них — из страничного кэша). Меньшая точность или больше RAM устранят это',
    '@storage.nvme': 'NVMe',
    '@storage.ssd': 'SSD',
    '@storage.hdd': 'HDD',
    '@storage.network': 'сетевого хранилища',
    '@storage.virtual': 'виртуального диска',
    '@storage.memory': 'RAM-диска',
    '@storage.unknown': 'накопителя неизвестного типа',
    '@rate_source.measured': 'измерено',
    '@rate_source.assumed': 'предположение',
  },
  en: {
    'fit.ram_unknown': 'RAM size is unknown on this system; set the memory budget explicitly',
    'fit.in_ram':
      'weights {weights_gib} GiB + KV({context} tokens) and buffers {other_gib} GiB fit into {usable_gib} GiB usable RAM',
    'fit.cannot_run_overhead':
      'even without weights, KV({context} tokens) and buffers need {other_gib} GiB of {usable_gib} GiB usable RAM',
    'fit.cannot_run_streaming.dense':
      'weights {weights_gib} GiB do not fit into {usable_gib} GiB usable RAM; streaming them from {storage} {disk_mbps} MB/s ({rate_source}) would take ~{seconds_per_token} s per token (dense: every token scans all weights, larger than the page cache, so almost nothing is served from it)',
    'fit.cannot_run_streaming.moe':
      'weights {weights_gib} GiB do not fit into {usable_gib} GiB usable RAM; streaming them from {storage} {disk_mbps} MB/s ({rate_source}) would take ~{seconds_per_token} s per token (MoE: {active_pct} % of the weights read per token, ~{cache_pct} % of them from the page cache)',
    'fit.offload':
      'weights {weights_gib} GiB exceed {usable_gib} GiB usable RAM; they are memory-mapped and re-read from disk',
    'offload.dense':
      'performance warning: weights stream from {storage} {disk_mbps} MB/s ({rate_source}); estimated ≤ {tps} tokens/s (dense: every token scans all weights, larger than the page cache, so almost nothing is served from it). A smaller precision or more RAM avoids this',
    'offload.moe':
      'performance warning: weights stream from {storage} {disk_mbps} MB/s ({rate_source}); estimated ≤ {tps} tokens/s (MoE: {active_pct} % of the weights read per token, ~{cache_pct} % of them from the page cache). A smaller precision or more RAM avoids this',
    '@storage.nvme': 'NVMe',
    '@storage.ssd': 'SSD',
    '@storage.hdd': 'HDD',
    '@storage.network': 'network storage',
    '@storage.virtual': 'virtual disk',
    '@storage.memory': 'RAM disk',
    '@storage.unknown': 'storage of unknown type',
    '@rate_source.measured': 'measured',
    '@rate_source.assumed': 'assumed',
  },
  kk: {
    'fit.ram_unknown': 'Бұл жүйеде RAM көлемі белгісіз; жад бюджетін анық көрсетіңіз',
    'fit.in_ram':
      'Салмақтар {weights_gib} ГиБ + {context} токенге арналған KV және буферлер {other_gib} ГиБ пайдалануға болатын {usable_gib} ГиБ RAM-ға сыяды',
    'fit.cannot_run_overhead':
      'Салмақтарсыз да {context} токенге арналған KV мен буферлерге пайдалануға болатын {usable_gib} ГиБ RAM ішінен {other_gib} ГиБ қажет',
    'fit.cannot_run_streaming.dense':
      'Салмақтар {weights_gib} ГиБ пайдалануға болатын {usable_gib} ГиБ RAM-ға сыймайды; оларды {storage} құрылғысынан ({disk_mbps} МБ/с, {rate_source}) оқу бір токенге ~{seconds_per_token} с алар еді (тығыз модель: әр токен барлық салмақтарды оқиды, олар бет кэшінен үлкен, сондықтан кэштен іс жүзінде ештеңе алынбайды)',
    'fit.cannot_run_streaming.moe':
      'Салмақтар {weights_gib} ГиБ пайдалануға болатын {usable_gib} ГиБ RAM-ға сыймайды; оларды {storage} құрылғысынан ({disk_mbps} МБ/с, {rate_source}) оқу бір токенге ~{seconds_per_token} с алар еді (MoE: бір токенге салмақтардың {active_pct} % оқылады, олардың ~{cache_pct} % бет кэшінен алынады)',
    'fit.offload':
      'Салмақтар {weights_gib} ГиБ пайдалануға болатын {usable_gib} ГиБ RAM-нан үлкен; олар жадқа бейнеленіп, дискіден қайта оқылады',
    'offload.dense':
      'Өнімділік туралы ескерту: салмақтар {storage} құрылғысынан ({disk_mbps} МБ/с, {rate_source}) оқылады; бағалау ≤ {tps} токен/с (тығыз модель: әр токен барлық салмақтарды оқиды, олар бет кэшінен үлкен, сондықтан кэштен іс жүзінде ештеңе алынбайды). Төменірек дәлдік немесе көбірек RAM бұны болдырмайды',
    'offload.moe':
      'Өнімділік туралы ескерту: салмақтар {storage} құрылғысынан ({disk_mbps} МБ/с, {rate_source}) оқылады; бағалау ≤ {tps} токен/с (MoE: бір токенге салмақтардың {active_pct} % оқылады, олардың ~{cache_pct} % бет кэшінен алынады). Төменірек дәлдік немесе көбірек RAM бұны болдырмайды',
    '@storage.nvme': 'NVMe',
    '@storage.ssd': 'SSD',
    '@storage.hdd': 'HDD',
    '@storage.network': 'желілік қойма',
    '@storage.virtual': 'виртуалды диск',
    '@storage.memory': 'RAM-диск',
    '@storage.unknown': 'түрі белгісіз қойма',
    '@rate_source.measured': 'өлшенген',
    '@rate_source.assumed': 'болжамды',
  },
});

/** nano-download `error_code` (задание и файлы, события `state` / `file_state`). */
export const downloadReasonMessages = defineMessages({
  ru: {
    'download.interrupted_by_restart': 'Прервано перезапуском',
    'download.token_required': 'Нужен токен: укажите токен доступа снова и продолжите',
    'download.token_required_files':
      'Нужен токен для {files}: укажите токен доступа снова и продолжите',
    'download.no_space':
      'Недостаточно свободного места в {dir}: нужно {need} (осталось скачать {remaining} + запас {margin}), доступно {available}',
    'download.cannot_create': 'Не удалось создать {path}: {error}',
    'download.cannot_prepare': 'Не удалось подготовить {path}: {error}',
    'download.cannot_truncate': 'Не удалось обрезать {path}: {error}',
    'download.cannot_open': 'Не удалось открыть {path}: {error}',
    'download.cannot_write': 'Не удалось записать {path}: {error}',
    'download.cannot_move': 'Не удалось переместить файл в {path}: {error}',
    'download.cannot_resolve': 'Не удалось разрешить путь {path}: {error}',
    'download.no_parent': 'У {path} нет родительского каталога',
    'download.outside_destination':
      '{path} указывает за пределы каталога назначения (символическая ссылка?)',
    'download.symlink': '{path} — символическая ссылка',
    'download.gave_up_restarts': '{cause}; остановлено, перезапусков: {restarts}',
    'download.gave_up_attempts': '{cause} (остановлено, попыток: {attempts})',
    'download.size_mismatch':
      'Размер {file} не совпадает: ожидалось {expected} байт, получено {actual}',
    'download.size_mismatch_server':
      'Размер {file} не совпадает: ожидалось {expected} байт, сервер сообщает {reported}',
    'download.hash_mismatch':
      'SHA-256 {file} не совпадает: ожидалось {expected}, получено {actual}',
    'download.too_large': 'Сервер прислал больше ожидаемых {limit} байт для {file}',
    'download.bad_content_range': 'Ответ 206 без корректного Content-Range',
    'download.wrong_resume_offset': 'Сервер продолжил с байта {got} вместо {expected}',
    'download.changed_on_server': 'Файл изменился на сервере',
    'download.range_not_satisfiable': 'Сервер не может выдать запрошенный диапазон',
    'download.access_denied':
      'HTTP {status}: доступ запрещён — файл требует аутентификации или модель закрыта (укажите действующий токен доступа и примите условия модели в каталоге)',
    'download.not_found': 'HTTP {status}: файл не найден по адресу {url}',
    'download.http_status': 'HTTP {status}',
    'download.unexpected_status': 'Неожиданный HTTP-статус {status}',
    'download.interrupted': 'Загрузка прервана: {detail}',
    'download.connection_closed': 'Соединение закрыто на {offset} из {total} байт',
    'download.disk_filling':
      'Сервер присылает данные неизвестного размера, и диск заполняется: {detail}',
    'download.network': 'Сетевая ошибка: {detail}',
  },
  en: {
    'download.interrupted_by_restart': 'interrupted by a restart',
    'download.token_required': 'token required: supply the access token again and resume',
    'download.token_required_files':
      'token required for {files}: supply the access token again and resume',
    'download.no_space':
      'resource limit: not enough free space in {dir}: need {need} (remaining {remaining} + margin {margin}), available {available}',
    'download.cannot_create': 'cannot create {path}: {error}',
    'download.cannot_prepare': 'cannot prepare {path}: {error}',
    'download.cannot_truncate': 'cannot truncate {path}: {error}',
    'download.cannot_open': 'cannot open {path}: {error}',
    'download.cannot_write': 'cannot write {path}: {error}',
    'download.cannot_move': 'cannot move the file into {path}: {error}',
    'download.cannot_resolve': 'cannot resolve {path}: {error}',
    'download.no_parent': '{path} has no parent directory',
    'download.outside_destination': '{path} resolves outside the destination directory (symlink?)',
    'download.symlink': '{path} is a symbolic link',
    'download.gave_up_restarts': '{cause}; gave up after {restarts} restarts',
    'download.gave_up_attempts': '{cause} (gave up after {attempts} attempts)',
    'download.size_mismatch': 'size mismatch for {file}: expected {expected} bytes, got {actual}',
    'download.size_mismatch_server':
      'size mismatch for {file}: expected {expected} bytes, server reports {reported}',
    'download.hash_mismatch': 'SHA-256 mismatch for {file}: expected {expected}, actual {actual}',
    'download.too_large': 'server sent more than the expected {limit} bytes for {file}',
    'download.bad_content_range': '206 response without a valid Content-Range',
    'download.wrong_resume_offset': 'server resumed at byte {got} instead of {expected}',
    'download.changed_on_server': 'the file changed on the server',
    'download.range_not_satisfiable': 'range not satisfiable',
    'download.access_denied':
      "HTTP {status}: access denied — the file requires authentication or the model is gated (supply a valid access token and accept the model's terms on the hub)",
    'download.not_found': 'HTTP {status}: file not found at {url}',
    'download.http_status': 'HTTP {status}',
    'download.unexpected_status': 'unexpected HTTP status {status}',
    'download.interrupted': 'download interrupted: {detail}',
    'download.connection_closed': 'connection closed at {offset} of {total} bytes',
    'download.disk_filling':
      'the server sent a body of unknown size and the disk is filling up: {detail}',
    'download.network': '{detail}',
  },
  kk: {
    'download.interrupted_by_restart': 'Қайта іске қосу салдарынан үзілді',
    'download.token_required': 'Токен қажет: қатынау токенін қайта енгізіп, жалғастырыңыз',
    'download.token_required_files':
      '{files} үшін токен қажет: қатынау токенін қайта енгізіп, жалғастырыңыз',
    'download.no_space':
      '{dir} ішінде бос орын жеткіліксіз: {need} қажет (жүктеп алуға қалғаны {remaining} + қор {margin}), қолжетімді {available}',
    'download.cannot_create': '{path} жасау мүмкін болмады: {error}',
    'download.cannot_prepare': '{path} дайындау мүмкін болмады: {error}',
    'download.cannot_truncate': '{path} қысқарту мүмкін болмады: {error}',
    'download.cannot_open': '{path} ашу мүмкін болмады: {error}',
    'download.cannot_write': '{path} жазу мүмкін болмады: {error}',
    'download.cannot_move': 'Файлды {path} орнына жылжыту мүмкін болмады: {error}',
    'download.cannot_resolve': '{path} жолын анықтау мүмкін болмады: {error}',
    'download.no_parent': '{path} жолының ата-каталогы жоқ',
    'download.outside_destination':
      '{path} мақсатты каталогтан тыс жерге сілтейді (символдық сілтеме ме?)',
    'download.symlink': '{path} — символдық сілтеме',
    'download.gave_up_restarts': '{cause}; қайта бастау саны: {restarts}, тоқтатылды',
    'download.gave_up_attempts': '{cause} (әрекет саны: {attempts}, тоқтатылды)',
    'download.size_mismatch':
      '{file} өлшемі сәйкес емес: {expected} байт күтілді, алынғаны {actual}',
    'download.size_mismatch_server':
      '{file} өлшемі сәйкес емес: {expected} байт күтілді, сервер хабарлағаны {reported}',
    'download.hash_mismatch': '{file} SHA-256 сәйкес емес: күтілгені {expected}, алынғаны {actual}',
    'download.too_large': 'Сервер {file} үшін күтілген {limit} байттан көп жіберді',
    'download.bad_content_range': 'Дұрыс Content-Range жоқ 206 жауабы',
    'download.wrong_resume_offset': 'Сервер {expected} байттың орнына {got} байттан жалғастырды',
    'download.changed_on_server': 'Файл серверде өзгерді',
    'download.range_not_satisfiable': 'Сервер сұралған ауқымды бере алмайды',
    'download.access_denied':
      'HTTP {status}: қатынауға тыйым салынған — файл аутентификацияны талап етеді немесе модель жабық (жарамды қатынау токенін көрсетіп, каталогта модель шарттарын қабылдаңыз)',
    'download.not_found': 'HTTP {status}: {url} мекенжайында файл табылмады',
    'download.http_status': 'HTTP {status}',
    'download.unexpected_status': 'Күтпеген HTTP күйі: {status}',
    'download.interrupted': 'Жүктеп алу үзілді: {detail}',
    'download.connection_closed': 'Байланыс жабылды: {offset} / {total} байт',
    'download.disk_filling':
      'Сервер өлшемі белгісіз деректерді жіберуде, диск толып барады: {detail}',
    'download.network': 'Желі қатесі: {detail}',
  },
});

/** nano-api `vision.*`: image input of `/v1/chat/completions` (error `reason`). */
export const visionReasonMessages = defineMessages({
  ru: {
    'vision.not_data_url':
      'изображения передаются как data: URL (data:image/png;base64,...); Nano не скачивает изображения по ссылкам',
    'vision.bad_part': 'в части image_url нужно поле image_url.url',
    'vision.bad_base64': 'data URL изображения — некорректный base64',
    'vision.too_large': 'изображение весит {size_mb} МБ; предел — {max_mb} МБ',
    'vision.unsupported_format':
      'неподдерживаемый формат изображения: отправьте PNG, JPEG или WebP',
    'vision.undecodable': 'не удалось декодировать изображение: {detail}',
    'vision.too_many_pixels':
      'изображение {width}×{height} пикселей; предел — {max_mp} мегапикселей',
    'vision.too_many_images': 'в одном запросе {count} изображений; предел — {max}',
    'vision.not_user': 'изображения принимаются только в сообщениях пользователя',
    'vision.with_tools':
      'изображения пока нельзя сочетать с инструментами; отправьте изображение без инструментов',
    'vision.model_without_vision':
      'модель «{model}» не принимает изображения: у неё нет визуального проектора (mmproj); выберите модель со зрением',
    'vision.model_vision_off':
      'ввод изображений для модели «{model}» выключен; включите «Зрение» в разделе «Модели» или выберите другую модель',
    'vision.disabled_globally':
      'ввод изображений выключен на этом сервере ([vision] enabled = false или бюджет памяти меньше 2 ГБ)',
    'vision.not_loaded_with_projector':
      'модель «{model}» загружена без визуального проектора (см. её последнюю ошибку); выгрузите и загрузите её снова',
    'vision.no_vision_model':
      'ни одна установленная модель не принимает изображения: свяжите визуальный проектор (mmproj) с моделью или выберите модель со зрением',
  },
  en: {
    'vision.not_data_url':
      'images must be sent as data: URLs (data:image/png;base64,...); Nano does not download images from links',
    'vision.bad_part': 'an image_url content part needs image_url.url',
    'vision.bad_base64': 'the image data URL is not valid base64',
    'vision.too_large': 'the image is {size_mb} MB; the limit is {max_mb} MB',
    'vision.unsupported_format': 'unsupported image format: send PNG, JPEG or WebP',
    'vision.undecodable': 'the image could not be decoded: {detail}',
    'vision.too_many_pixels':
      'the image is {width}×{height} pixels; the limit is {max_mp} megapixels',
    'vision.too_many_images': '{count} images in one request; the limit is {max}',
    'vision.not_user': 'images are accepted in user messages only',
    'vision.with_tools': 'images cannot be combined with tools yet; send the image without tools',
    'vision.model_without_vision':
      'model "{model}" does not accept images: it has no vision projector (mmproj); choose a model with vision',
    'vision.model_vision_off':
      'image input is switched off for model "{model}"; turn on Vision for it in Models or choose another model',
    'vision.disabled_globally':
      'image input is switched off on this server ([vision] enabled = false, or the RAM budget is below 2 GB)',
    'vision.not_loaded_with_projector':
      'model "{model}" is loaded without its vision projector (see its last error); unload and load it again',
    'vision.no_vision_model':
      'no installed model accepts images: link a vision projector (mmproj) to a model or choose one with vision',
  },
  kk: {
    'vision.not_data_url':
      'суреттер data: URL түрінде жіберіледі (data:image/png;base64,...); Nano суреттерді сілтеме арқылы жүктемейді',
    'vision.bad_part': 'image_url бөлігінде image_url.url өрісі қажет',
    'vision.bad_base64': 'суреттің data URL-і жарамды base64 емес',
    'vision.too_large': 'сурет көлемі {size_mb} МБ; шегі — {max_mb} МБ',
    'vision.unsupported_format':
      'сурет пішімі қолдау көрсетілмейді: PNG, JPEG немесе WebP жіберіңіз',
    'vision.undecodable': 'суретті декодтау мүмкін болмады: {detail}',
    'vision.too_many_pixels': 'сурет {width}×{height} пиксель; шегі — {max_mp} мегапиксель',
    'vision.too_many_images': 'бір сұрауда {count} сурет; шегі — {max}',
    'vision.not_user': 'суреттер тек пайдаланушы хабарламаларында қабылданады',
    'vision.with_tools':
      'суреттерді әзірге құралдармен бірге қолдануға болмайды; суретті құралдарсыз жіберіңіз',
    'vision.model_without_vision':
      '«{model}» моделі суреттерді қабылдамайды: оның көру проекторы (mmproj) жоқ; көру мүмкіндігі бар модельді таңдаңыз',
    'vision.model_vision_off':
      '«{model}» моделі үшін сурет енгізу өшірулі; «Модельдер» бөлімінде «Көру» мүмкіндігін қосыңыз немесе басқа модельді таңдаңыз',
    'vision.disabled_globally':
      'бұл серверде сурет енгізу өшірулі ([vision] enabled = false немесе жад бюджеті 2 ГБ-тан аз)',
    'vision.not_loaded_with_projector':
      '«{model}» моделі көру проекторынсыз жүктелген (соңғы қатесін қараңыз); оны жадтан шығарып, қайта жүктеңіз',
    'vision.no_vision_model':
      'орнатылған модельдердің ешқайсысы суретті қабылдамайды: модельге көру проекторын (mmproj) байланыстырыңыз немесе көру мүмкіндігі бар модельді таңдаңыз',
  },
});
