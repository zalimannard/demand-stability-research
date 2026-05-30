"""Generate thesis presentation PPTX for Колесников Д.А.

Picks the most recent figures dir from outputs/runs/<ts>/figures (versioned
mode) or falls back to outputs/figures/, outputs/thesis_full/figures/ in that
order. Set FIGURES_DIR env var to override.
"""
from __future__ import annotations

import os
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt


def _latest_figures_dir() -> Path:
    project_root = Path(__file__).resolve().parent.parent
    env = os.environ.get("FIGURES_DIR")
    if env:
        return Path(env)
    outputs = project_root / "outputs"
    # Newest versioned-run figures across any base, e.g.
    # outputs/thesis_full/runs/<ts>_<sha>/figures or outputs/runs/<...>/figures.
    if outputs.exists():
        run_figs = [p for p in outputs.glob("**/runs/*/figures") if any(p.glob("*.png"))]
        if run_figs:
            return max(run_figs, key=lambda p: p.stat().st_mtime)
        for base in ("thesis_full", "thesis_smoke"):
            latest = outputs / base / "latest" / "figures"
            if latest.exists() and any(latest.glob("*.png")):
                return latest
    for candidate in (
        outputs / "thesis_full" / "figures",
        outputs / "figures",
    ):
        if candidate.exists() and any(candidate.glob("*.png")):
            return candidate
    return outputs / "figures"


FIGURES = _latest_figures_dir()
OUT = Path(__file__).resolve().parent.parent / "reports/09-405 Колесников Д.А. Презентация.pptx"

DARK  = RGBColor(0x1F, 0x38, 0x64)
BLACK = RGBColor(0x26, 0x26, 0x26)
GRAY  = RGBColor(0x60, 0x60, 0x60)
BLUE  = RGBColor(0x2E, 0x74, 0xB5)

# Image pixel dimensions → aspect ratios
# actual_vs_prediction : 2610 × 1977  →  w/h = 1.3202
# stability_heatmap    : 2083 × 696   →  w/h = 2.9928
# rank_stability       : 2083 × 696   →  w/h = 2.9928
# segment_rmse         : 1600 × 960   →  w/h = 1.6667
AR_ACTUAL  = 2610 / 1977
AR_HEATMAP = 2083 / 696
AR_RANK    = 2083 / 696
AR_SEGMENT = 1600 / 960


def _run(p, text: str, size: int, bold: bool = False, color: RGBColor = BLACK):
    r = p.add_run()
    r.text = text
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color
    r.font.name = "Calibri"
    return r


def tb(slide, left, top, width, height, text: str, size: int,
       bold: bool = False, color: RGBColor = BLACK,
       align=PP_ALIGN.JUSTIFY, wrap: bool = True):
    shape = slide.shapes.add_textbox(left, top, width, height)
    tf = shape.text_frame
    tf.word_wrap = wrap
    p = tf.paragraphs[0]
    p.alignment = align
    _run(p, text, size, bold, color)
    return tf


def para(tf, text: str, size: int, bold: bool = False,
         color: RGBColor = BLACK, align=PP_ALIGN.JUSTIFY, gap: int = 0):
    p = tf.add_paragraph()
    p.alignment = align
    if gap:
        p.space_before = Pt(gap)
    _run(p, text, size, bold, color)
    return p


def heading(slide, text: str):
    tb(slide, Inches(0.6), Inches(0.28), Inches(12.1), Inches(0.8),
       text, size=26, bold=True, color=DARK, align=PP_ALIGN.LEFT)
    ln = slide.shapes.add_shape(1, Inches(0.6), Inches(1.0), Inches(12.1), Pt(2))
    ln.line.color.rgb = BLUE
    ln.line.width = Pt(1.5)
    ln.fill.background()


def img(slide, path: str, left, top, width, ar: float):
    """Add picture with correct aspect ratio given width."""
    slide.shapes.add_picture(str(path), left, top, width, int(width / ar))


def notes(slide, text: str):
    slide.notes_slide.notes_text_frame.text = text


def blank(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


prs = Presentation()
prs.slide_width  = Inches(13.333)
prs.slide_height = Inches(7.5)

# ── Slide 1: Титульник ───────────────────────────────────────────────
s = blank(prs)

tb(s, Inches(0.7), Inches(0.4), Inches(11.9), Inches(1.3),
   "КАЗАНСКИЙ (ПРИВОЛЖСКИЙ) ФЕДЕРАЛЬНЫЙ УНИВЕРСИТЕТ\n"
   "ИНСТИТУТ ВЫЧИСЛИТЕЛЬНОЙ МАТЕМАТИКИ И ИНФОРМАЦИОННЫХ ТЕХНОЛОГИЙ\n"
   "КАФЕДРА АНАЛИЗА ДАННЫХ И ТЕХНОЛОГИЙ ПРОГРАММИРОВАНИЯ",
   size=13, color=DARK, align=PP_ALIGN.CENTER)

ln = s.shapes.add_shape(1, Inches(0.7), Inches(1.8), Inches(11.9), Pt(2))
ln.line.color.rgb = BLUE; ln.line.width = Pt(1); ln.fill.background()

tb(s, Inches(0.7), Inches(1.95), Inches(11.9), Inches(0.45),
   "Выпускная квалификационная работа на тему:",
   size=15, color=GRAY, align=PP_ALIGN.CENTER)

tb(s, Inches(0.9), Inches(2.55), Inches(11.5), Inches(1.9),
   "Анализ устойчивости моделей прогнозирования спроса\n"
   "в условиях волатильного рынка",
   size=30, bold=True, color=DARK, align=PP_ALIGN.CENTER)

tf_info = tb(s, Inches(7.5), Inches(5.35), Inches(5.5), Inches(0.45),
             "Работу выполнил:", size=13, color=GRAY, align=PP_ALIGN.RIGHT)
para(tf_info, "студент гр. 09-405, Колесников Д.А.", 13, color=BLACK, align=PP_ALIGN.RIGHT)
para(tf_info, "", 7)
para(tf_info, "Научный руководитель:", 13, color=GRAY, align=PP_ALIGN.RIGHT)
para(tf_info, "доц. каф. АДТП, Кузнецова И.С.", 13, color=BLACK, align=PP_ALIGN.RIGHT)

tb(s, Inches(0.7), Inches(6.95), Inches(11.9), Inches(0.4),
   "Казань — 2026", size=13, color=GRAY, align=PP_ALIGN.CENTER)

notes(s,
    "Слайд 1 — Титульник (~15 сек)\n\n"
    "Добрый день. Меня зовут Колесников Дмитрий. "
    "Тема моей выпускной квалификационной работы — "
    "«Анализ устойчивости моделей прогнозирования спроса в условиях волатильного рынка». "
    "Научный руководитель — Кузнецова Ирина Сергеевна.")

# ── Slide 2: Актуальность ────────────────────────────────────────────
s = blank(prs)
heading(s, "Актуальность")

tf = tb(s, Inches(0.6), Inches(1.15), Inches(12.1), Inches(0.6),
        "Прогнозирование спроса критично для ритейла и логистики: "
        "ошибки приводят к дефициту товара или избыточным складским затратам.",
        size=17, color=BLACK)
para(tf, "", 8)
para(tf, "Проблема:", 18, bold=True, color=DARK, align=PP_ALIGN.LEFT)
for b in [
    "Реальный спрос нестабилен — акции, сезонность, внешние шоки",
    "Исследования оценивают среднюю точность, но не устойчивость при возмущениях",
    "Модель, лучшая «в среднем», может резко деградировать при изменении условий",
]:
    para(tf, f"    • {b}", 17, color=BLACK)
para(tf, "", 8)
para(tf, "Открытый вопрос:", 18, bold=True, color=DARK, align=PP_ALIGN.LEFT)
para(tf, "    Какая модель сохраняет точность при изменении объёма данных, "
         "набора признаков и случайности обучения?", 17, color=BLACK)

notes(s,
    "Слайд 2 — Актуальность (~35 сек)\n\n"
    "Прогнозирование спроса — это основа управления запасами в ритейле. "
    "Ошибка в прогнозе приводит либо к дефициту, либо к лишним затратам на хранение. "
    "Большинство работ сравнивают модели по средней точности, "
    "но не задаются вопросом: что происходит с моделью, если данные меняются? "
    "Именно этот вопрос — ключевой в моей работе.")

# ── Slide 3: Цель и методология ──────────────────────────────────────
s = blank(prs)
heading(s, "Цель и методология")

tf_l = tb(s, Inches(0.6), Inches(1.2), Inches(5.9), Inches(0.45),
          "Цель:", size=18, bold=True, color=DARK, align=PP_ALIGN.LEFT)
para(tf_l, "Сравнить устойчивость пяти моделей прогнозирования "
           "при различных возмущениях данных.", 16, color=BLACK)
para(tf_l, "", 8)
para(tf_l, "Данные:", 18, bold=True, color=DARK, align=PP_ALIGN.LEFT)
para(tf_l, "M5 Forecasting Challenge (Walmart, США)", 16, color=BLACK)
para(tf_l, "70 рядов «отдел × магазин» · 5+ лет (2011–2016)", 16, color=BLACK)
para(tf_l, "", 8)
para(tf_l, "Модели:", 18, bold=True, color=DARK, align=PP_ALIGN.LEFT)
for m in ["Seasonal Naive — базовый", "ElasticNet",
          "Random Forest", "Gradient Boosting", "Ensemble (взвешенный)"]:
    para(tf_l, f"    • {m}", 15, color=BLACK, align=PP_ALIGN.LEFT)
para(tf_l, "", 8)
para(tf_l, "Бэктестинг:", 18, bold=True, color=DARK, align=PP_ALIGN.LEFT)
para(tf_l, "3 скользящих фолда · горизонт 28 дней", 16, color=BLACK)

tf_r = tb(s, Inches(7.0), Inches(1.2), Inches(5.9), Inches(0.45),
          "Сценарии анализа устойчивости:", size=18, bold=True, color=DARK, align=PP_ALIGN.LEFT)
for name, detail in [
    ("Random seed", "воспроизводимость обучения"),
    ("Урезание истории", "до 70% данных"),
    ("Удаление признаков", "группы: цена / скользящие"),
    ("Шум в признаках", "σ = 3%"),
]:
    para(tf_r, f"    • {name} — {detail}", 16, color=BLACK, align=PP_ALIGN.LEFT)
para(tf_r, "", 8)
para(tf_r, "Метрика устойчивости:", 18, bold=True, color=DARK, align=PP_ALIGN.LEFT)
para(tf_r, "CV(RMSE) — коэффициент вариации RMSE по всем сценариям.\n"
           "Чем ниже — тем стабильнее модель.", 16, color=BLACK)
para(tf_r, "", 8)
para(tf_r, "Сегментация рядов:", 18, bold=True, color=DARK, align=PP_ALIGN.LEFT)
para(tf_r, "calm / volatile по коэффициенту вариации исторического спроса", 16, color=BLACK)

notes(s,
    "Слайд 3 — Методология (~40 сек)\n\n"
    "Данные — открытый датасет M5 от Walmart: "
    "70 временных рядов на уровне «отдел × магазин», более пяти лет наблюдений. "
    "Я сравниваю пять моделей: от простого сезонного наивного до взвешенного ансамбля. "
    "Для оценки устойчивости каждая модель перезапускается в девяти сценариях: "
    "разные сиды, урезанная история, удалённые группы признаков и зашумлённые данные. "
    "Итоговая метрика — коэффициент вариации RMSE: чем ниже, тем стабильнее.")

# ── Slide 4: actual vs prediction ────────────────────────────────────
# AR = 1.3202  →  constrain by height, center horizontally
s = blank(prs)
heading(s, "Прогнозы моделей на реальных данных")

tf = tb(s, Inches(0.6), Inches(1.12), Inches(12.1), Inches(0.5),
        "Каждая строка — одна модель, каждый столбец — один временной ряд. "
        "Синяя линия — фактический спрос, оранжевая пунктирная — прогноз модели. "
        "ML-модели адаптируются к тренду и сезонности; Seasonal Naive повторяет прошлое.",
        size=14, color=BLACK)

img_h = Inches(5.55)
img_w = img_h * AR_ACTUAL
img_left = (prs.slide_width - img_w) / 2
s.shapes.add_picture(str(FIGURES / "actual_vs_prediction.png"),
                     img_left, Inches(1.78), img_w, img_h)

notes(s,
    "Слайд 4 — Прогнозы (~30 сек)\n\n"
    "На этом графике — прогнозы всех пяти моделей для нескольких рядов. "
    "Синяя линия — реальный спрос, оранжевая — прогноз. "
    "Видно, что ML-модели в целом хорошо следуют за трендом и сезонностью, "
    "тогда как сезонный наивный повторяет прошлое без адаптации. "
    "Здесь спрос — десятки и сотни единиц в день: агрегация по отделу и магазину "
    "делает ряды содержательными.")

# ── Slide 5: stability heatmap ───────────────────────────────────────
# AR = 2.993  →  full slide width, correct height
s = blank(prs)
heading(s, "RMSE по сценариям возмущений")

tf = tb(s, Inches(0.6), Inches(1.12), Inches(12.1), Inches(0.5),
        "Каждая ячейка — средний RMSE модели в данном сценарии. "
        "Цвет отражает относительный ранг внутри сценария: жёлтый — лучший результат, "
        "красный — худший. Число в ячейке — абсолютное значение RMSE.",
        size=15, color=BLACK)

img_w_5 = Inches(12.5)
img_h_5 = img_w_5 / AR_HEATMAP
s.shapes.add_picture(str(FIGURES / "stability_heatmap.png"),
                     Inches(0.4), Inches(1.78), img_w_5, img_h_5)

notes(s,
    "Слайд 5 — Тепловая карта RMSE (~30 сек)\n\n"
    "Тепловая карта показывает абсолютный RMSE каждой модели "
    "в каждом из девяти сценариев возмущения. "
    "Цвет ячейки — относительный ранг: жёлтый — лучший в данном сценарии, красный — худший. "
    "Хорошо видно, что Ensemble и Gradient Boosting стабильно показывают низкий RMSE, "
    "тогда как Seasonal Naive значительно уступает при изменении признаков.")

# ── Slide 6: rank stability ──────────────────────────────────────────
s = blank(prs)
heading(s, "Ранговая стабильность моделей")

tf = tb(s, Inches(0.6), Inches(1.12), Inches(12.1), Inches(0.5),
        "Ранг модели в каждом сценарии: 1 — лучший, 5 — худший. "
        "Зелёный цвет означает стабильно высокое место, красный — нестабильное. "
        "Строки упорядочены по среднему рангу: наиболее устойчивые — вверху.",
        size=15, color=BLACK)

img_w_6 = Inches(12.5)
img_h_6 = img_w_6 / AR_RANK
s.shapes.add_picture(str(FIGURES / "rank_stability.png"),
                     Inches(0.4), Inches(1.78), img_w_6, img_h_6)

notes(s,
    "Слайд 6 — Ранги (~25 сек)\n\n"
    "Ранговая карта показывает позицию каждой модели в каждом сценарии. "
    "Зелёный — первое место, красный — последнее. "
    "Строки отсортированы по среднему рангу: наиболее устойчивые — вверху. "
    "Ensemble стабильно держится в первой тройке во всех сценариях.")

# ── Slide 7: segment RMSE ────────────────────────────────────────────
# AR = 1.6667  →  image on right, text on left
s = blank(prs)
heading(s, "Качество прогноза по сегментам спроса")

tf = tb(s, Inches(0.6), Inches(1.2), Inches(4.7), Inches(0.45),
        "Ряды разделены на два сегмента:", size=17, bold=True,
        color=DARK, align=PP_ALIGN.LEFT)
para(tf, "    calm — стабильный спрос (низкий CV)", 16, color=BLACK, align=PP_ALIGN.LEFT)
para(tf, "    volatile — волатильный спрос (высокий CV)", 16, color=BLACK, align=PP_ALIGN.LEFT)
para(tf, "", 10)
para(tf, "Ключевые наблюдения:", 17, bold=True, color=DARK, align=PP_ALIGN.LEFT)
para(tf, "Разрыв между моделями значительно шире на волатильных рядах — "
         "именно там устойчивость имеет наибольшее практическое значение.", 16, color=BLACK)
para(tf, "", 8)
para(tf, "Ensemble показывает наименьший RMSE в обоих сегментах.", 16, color=BLACK)

img_w_7 = Inches(8.1)
img_h_7 = img_w_7 / AR_SEGMENT
s.shapes.add_picture(str(FIGURES / "segment_rmse.png"),
                     Inches(5.0), Inches(1.3), img_w_7, img_h_7)

notes(s,
    "Слайд 7 — Сегменты (~30 сек)\n\n"
    "Я разделил все ряды на два сегмента: стабильные и волатильные — "
    "по коэффициенту вариации исторического спроса. "
    "Разрыв между моделями особенно велик на волатильных рядах — "
    "именно там устойчивость имеет наибольшее практическое значение. "
    "Ансамбль показывает наименьший RMSE в обоих сегментах.")

# ── Slide 8: Выводы ──────────────────────────────────────────────────
s = blank(prs)
heading(s, "Выводы")

tf = tb(s, Inches(0.6), Inches(1.2), Inches(12.1), Inches(0.45),
        "По результатам анализа устойчивости на данных M5 (70 рядов, 9 сценариев):",
        size=17, bold=True, color=DARK, align=PP_ALIGN.LEFT)
para(tf, "", 6)
for title, text in [
    ("Лучшая точность:",
     "Gradient Boosting и Ensemble — наименьший RMSE в большинстве сценариев"),
    ("Наибольшая устойчивость:",
     "Ensemble — минимальный CV(RMSE), стабильно в первой тройке во всех возмущениях"),
    ("Уязвимость базовой модели:",
     "Seasonal Naive критичен к признакам и резко деградирует без ценовых данных"),
    ("Эффект волатильности:",
     "Все модели теряют точность на нестабильных рядах, но ML-модели — значительно меньше"),
    ("Практический вывод:",
     "Ансамблирование даёт наилучший баланс точности и стабильности"),
]:
    p = para(tf, f"    • {title} ", 17, bold=True, color=DARK, align=PP_ALIGN.LEFT)
    _run(p, text, 17, bold=False, color=BLACK)
    para(tf, "", 4)
para(tf, "", 8)
para(tf, "Дальнейшие направления:  нейросетевые модели (LSTM, N-BEATS), "
         "интервальное прогнозирование, онлайн-адаптация к дрейфу данных.",
         16, color=GRAY, align=PP_ALIGN.LEFT)

notes(s,
    "Слайд 8 — Выводы (~30 сек)\n\n"
    "Подводя итог: из пяти сравниваемых моделей "
    "ансамбль показал лучший баланс точности и устойчивости — "
    "он стабильно держится в первой тройке во всех девяти сценариях. "
    "Gradient Boosting близок по точности, но чуть менее стабилен. "
    "Сезонный наивный — слабейший при изменении признаков. "
    "Спасибо за внимание, готов ответить на вопросы.")

# ── Save ─────────────────────────────────────────────────────────────
OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(str(OUT))
print(f"Saved: {OUT}")
print(f"Slides: {len(prs.slides)}")
