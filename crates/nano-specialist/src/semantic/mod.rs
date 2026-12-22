//! Semantic specialist: `classify` and `similarity` answered without generation, with the
//! static embedder and hard textual checks (positioning work, TD-060).
//!
//! Every decision is either confident or refused: `Err(reason)` sends the request to a
//! model. Nothing here is fitted to a benchmark: labels come from the request itself,
//! polarity from general seed words, and the few thresholds were picked on one half of the
//! dev split and checked on the other (docs/platform/positioning-embed.md).

pub mod classify;
pub mod similarity;
pub mod text;

use crate::StaticEmbedder;
use std::sync::Arc;

/// Seed words of the polarity axis: the seven paradigm pairs of Turney & Littman (2003,
/// "Measuring praise and criticism") with their Russian and Kazakh translations. General
/// words, chosen before looking at any task; not tuned.
const POSITIVE_SEEDS: &[&str] = &[
    "good",
    "nice",
    "excellent",
    "positive",
    "fortunate",
    "correct",
    "superior",
    "хороший",
    "приятный",
    "отличный",
    "положительный",
    "удачный",
    "правильный",
    "превосходный",
    "жақсы",
    "тамаша",
];
const NEGATIVE_SEEDS: &[&str] = &[
    "bad",
    "nasty",
    "poor",
    "negative",
    "unfortunate",
    "wrong",
    "inferior",
    "плохой",
    "противный",
    "бедный",
    "отрицательный",
    "неудачный",
    "неправильный",
    "худший",
    "жаман",
    "нашар",
];
const NEUTRAL_SEEDS: &[&str] = &["neutral", "нейтральный", "бейтарап"];

/// What the specialist answers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Task {
    Classify,
    Similarity,
}

impl Task {
    pub fn from_class(name: &str) -> Option<Task> {
        match name {
            "classify" => Some(Task::Classify),
            "similarity" => Some(Task::Similarity),
            _ => None,
        }
    }
}

/// A confident answer.
#[derive(Debug, Clone, PartialEq)]
pub struct Decision {
    pub answer: String,
    pub confidence: f32,
    /// Short trace for logs and `--explain`.
    pub reason: String,
}

/// The embedder plus the seed centroids, built once.
#[derive(Debug)]
pub struct SemanticModel {
    emb: Arc<StaticEmbedder>,
    axis: Vec<f32>,
    neutral: Vec<f32>,
}

impl SemanticModel {
    pub fn new(emb: Arc<StaticEmbedder>) -> Self {
        let centroid = |ws: &[&str]| {
            let mut c = vec![0f32; nano_core::Embedder::dim(emb.as_ref())];
            for w in ws {
                for (a, b) in c.iter_mut().zip(emb.embed_one(w)) {
                    *a += b;
                }
            }
            crate::l2_normalize(&mut c);
            c
        };
        let (p, n) = (centroid(POSITIVE_SEEDS), centroid(NEGATIVE_SEEDS));
        let axis = p.iter().zip(&n).map(|(a, b)| a - b).collect();
        let neutral = centroid(NEUTRAL_SEEDS);
        SemanticModel { emb, axis, neutral }
    }

    pub fn embedder(&self) -> &StaticEmbedder {
        &self.emb
    }

    /// Projection on the positive − negative axis.
    pub fn polarity(&self, v: &[f32]) -> f32 {
        dot(v, &self.axis)
    }

    pub fn neutral(&self) -> &[f32] {
        &self.neutral
    }

    /// Answer `req` (the user's text) or say why not.
    pub fn answer(&self, task: Task, req: &str) -> Result<Decision, String> {
        match task {
            Task::Classify => classify::classify(self, req),
            Task::Similarity => similarity::similarity(self, req),
        }
    }
}

/// Structural detector for the router (no embedder, microseconds): the request is a
/// meaning comparison or a classification with labels and a text of its own.
pub fn detect(req: &str) -> Option<Task> {
    if similarity::is_similarity_request(req) {
        Some(Task::Similarity)
    } else if classify::is_classify_request(req) {
        Some(Task::Classify)
    } else {
        None
    }
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Cosine of two L2-normalized vectors (0 for a zero vector).
pub fn cos(a: &[f32], b: &[f32]) -> f32 {
    dot(a, b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detector_ignores_ordinary_chat() {
        // The live-dialog probe (docs/quality/results/interactive-20261203/probe.py) and
        // other everyday requests: none is a classify/similarity request.
        for q in [
            "Привет",
            "Сколько будет двадцать четыре миллиона сто пятьдесят тысяч плюс триста двадцать?",
            "Как посмотреть логи в docker контейнере pension-api?",
            "Сколько будет 2+2? Объясни подробно, почему.",
            "Объясни разницу между TCP и UDP простыми словами.",
            "Напиши короткое письмо руководителю с просьбой перенести встречу с четверга на пятницу.",
            "Переведи на английский: «Мы перенесли релиз на следующую неделю из-за ошибок в модуле оплаты.»",
            "Что тяжелее: килограмм ваты или килограмм железа?",
            "Сколько дней между 1 марта 2026 и 15 апреля 2026 года?",
            "Какая столица Австралии?",
            "Посчитай 15% от 3200 и прибавь к результату 120. Покажи вычисления.",
            "Напиши функцию на Python, которая проверяет, является ли строка палиндромом, с примерами.",
            "Как сделать бэкап базы PostgreSQL и потом восстановить его?",
            "Напиши SQL-запрос: 10 последних заказов пользователя с id 5 из таблицы orders.",
            "Составь план изучения английского языка на месяц.",
            "Конвертируй 72 градуса Фаренгейта в Цельсий и объясни формулу.",
            "У Пети было 5 яблок. Он отдал 2 Маше, а потом купил ещё 4. Сколько яблок у Пети? Объясни по шагам.",
            "А как показать только последние 100 строк и с отметками времени?",
            "Реши задачу:\n\nУ тебя есть 3 коробки. В первой 12 яблок, во второй в 2 раза больше, чем в первой, а в \
             третьей на 5 яблок меньше, чем во второй.\n\n1. Сколько яблок всего?\n2. Если отдать 7 яблок, сколько \
             останется?\n3. Объясни решение кратко, по шагам.\n\nОтвет дай строго в формате:\nВсего: ...\n\
             Осталось: ...\nРешение: ...",
            "Ты — ИИ-ассистент, управляющий системой умного офиса.\n\nВ 09:00 система обнаружила, что все двери офиса \
             закрыты, но датчик движения зафиксировал человека внутри. Камеры временно не работают. Сотрудники \
             утверждают, что офис пуст.\n\nТвоя задача:\n1. Проанализируй ситуацию.\n2. Назови возможные объяснения \
             происходящего.\n3. Определи, какие действия следует предпринять в первую очередь.\n4. Объясни, почему \
             нельзя сразу делать вывод, что система неисправна или кто-то проник в офис.\n\nНе выдумывай факты, \
             которых нет в условии. Разделяй подтверждённые данные и предположения.\n\nОтвет дай кратко, \
             структурированно и логично.",
            "Что лучше для бэкенда: Go, Rust или Java?",
            "Choose between tea or coffee: which is healthier?",
            "Перескажи: «Вчера в городе прошёл фестиваль, собрались тысячи людей»",
        ] {
            assert_eq!(detect(q), None, "{q}");
        }
    }

    #[test]
    fn detector_finds_structured_requests() {
        assert_eq!(detect("Тональность (позитивная / негативная): «Курьер приехал вовремя»"), Some(Task::Classify));
        assert_eq!(
            detect("Which department? Options: billing, shipping.\nTicket: \"I was charged twice\""),
            Some(Task::Classify)
        );
        assert_eq!(detect("Do these mean the same?\n1) It rains.\n2) It is raining."), Some(Task::Similarity));
    }
}
