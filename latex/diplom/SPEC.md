# SPEC — мастер-план магистерской диссертации (для авторов-агентов)

Этот файл — единый источник правды для написания глав ВКР. Каждый агент пишет
ОДИН файл `chapters/*.tex`, строго следуя структуре, стилю и фактам ниже.
Файлы подключаются из `main.tex`. Преамбула — `preamble.tex` (НЕ менять).

## Метаданные
- Тема: «Анализ устойчивости моделей прогнозирования спроса в условиях волатильного рынка».
- Автор: Колесников Дмитрий Александрович, гр. 09-405, магистратура 2 курс.
- Направление: 38.04.05 Бизнес-информатика, профиль «Цифровые технологии в бизнесе».
- Кафедра: анализа данных и технологий программирования (КАДиТП), ИВМиИТ, КФУ, Казань, 2026.
- Научный руководитель: Чебакова Виолетта Юрьевна, к.ф.-м.н., доцент КАДиТП.
- Программный продукт: исследовательский конвейер в репозитории (Python 3.14), см. `CLAUDE.md`, `docs/methodology.md`, `src/`, `outputs/thesis_full/`.

## Источники истины для содержания (читать обязательно)
- `docs/methodology.md` — формальные определения устойчивости, все сценарии, литература, маппинг на главы.
- `docs/shock_calibration.md` — калибровка шоков под исторические события.
- `CLAUDE.md` — архитектура, модули, артефакты.
- `latex/diplom/facts.md` — РЕАЛЬНЫЕ ЧИСЛА из прогона `thesis_full` (заполняется отдельно; брать числа ТОЛЬКО оттуда, не выдумывать).
- `src/` — исходный код модулей (для главы реализации и листингов).

## Стиль (по методичке КАДиТП)
- Язык русский, научный стиль, повествование от 1 л. мн.ч. («рассмотрим», «получаем») или безлично.
- Буква «ё» используется последовательно по всему тексту. Кавычки «ёлочкой», внутренние — "лапки".
- Тире «—» (не дефис) в тексте; маркеры списков «--» (в LaTeX: уже настроено).
- Числа из `facts.md` приводить с разумной точностью (RMSE/MASE — 3 знака, доли — проценты).
- Не пересказывать учебники без ссылок; каждое заимствованное утверждение — со ссылкой [N].

## LaTeX-конвенции (ВАЖНО — единообразие)
- Заголовок главы: `\section{Название}` (нумеруется, с новой страницы автоматически). Подразделы: `\subsection{...}`, `\subsubsection{...}`. Слова «Глава» НЕ писать.
- Ненумерованные разделы (Введение/Заключение/Список): команда `\unnumberedchapter{Название}` (уже определена).
- Формулы: окружение `equation` (нумерация по разделам автоматическая). После формулы — пояснение символов: «где \(x\) — ...». Ссылка в тексте: «по формуле~(\ref{eq:mase})».
- Рисунки: `\begin{figure}[H]\centering\includegraphics[width=0.9\linewidth]{<path>}\caption{Название}\label{fig:...}\end{figure}`. Подпись «Рисунок N. Название» формируется автоматически. Графики прогона лежат в `outputs/thesis_full/runs/<ts>/figures/` (путь добавлен в graphicspath как `../../outputs/`; используйте относительный путь от outputs, напр. `thesis_full/runs/.../figures/mcb_diagram.png` — ТОЧНЫЙ путь см. в facts.md).
- Таблицы: `\begin{table}[H]\caption{Название}\label{tab:...}\centering\begin{tabular}{...}\toprule ... \bottomrule\end{tabular}\end{table}`. Подпись «Таблица N. Название» — над таблицей, справа (настроено). Все числа — из facts.md.
- Ссылки на источники: `\cite`-стиля НЕТ; вместо этого вручную «[1]», «[3, 5]» — номера соответствуют списку в `chapters/bibliography.tex` (нумерованный enumerate). Согласовать номера со списком (см. раздел «Литература» ниже — фиксированная нумерация).
- Листинги: `\begin{lstlisting}[language=Python,caption={...},label={lst:...}]` ... `\end{lstlisting}`. Большие листинги — в Приложение.

## Структура и распределение по файлам (4 главы = 4 задачи)

### `chapters/intro.tex` — Введение (2–4 стр.)
`\section{Введение}` нельзя (введение ненумерованное) → используйте `\unnumberedchapter{Введение}`.
Содержит по порядку: актуальность (волатильность рынков, COVID/санкции/Suez — см. shock_calibration); проблема (точность ≠ надёжность; модель-лидер может быть хрупкой); степень разработанности (кратко, со ссылками — Hyndman, Makridakis M5, Syntetos-Boylan, Diebold-Mariano, Demsar, Wickramasuriya, Hamilton, Lei); **цель**; **задачи** (ровно 4, нумерованные, начинаются с глагола, соответствуют главам 1–4); объект (модели прогнозирования спроса); предмет (их устойчивость в волатильных условиях); методы; научная новизна (формальный критерий устойчивости + сводный индекс + корректная методика recovery); практическая значимость; положения, выносимые на защиту (3–5); краткая структура работы.

### `chapters/chapter1.tex` — Глава 1. Прогнозирование спроса и устойчивость моделей (обзор)
1.1 Задача прогнозирования спроса на волатильном рынке (бизнес-контекст, временные ряды, интермиттентность).
1.2 Обзор классов моделей (наивные, статистические ARIMA/ETS/Theta, интермиттентные Croston/SBA/TSB, ML ElasticNet/RF/GB/LightGBM, квантильные, ансамбли, роутеры) — со ссылками.
1.3 Понятие устойчивости/робастности прогнозных моделей; существующие подходы; пробел (нет единого операционального критерия).
1.4 Метрики качества (MAE/RMSE/MASE/WRMSSE/pinball) и статистическая значимость (DM/Friedman-Nemenyi) — обзор.
1.5 Постановка задачи и требования к исследовательскому конвейеру (по сути ТЗ).

### `chapters/chapter2.tex` — Глава 2. Методология исследования устойчивости
2.1 Данные M5 и инженерия признаков (агрегация dept_store, лаги/скользящие/календарь/цены/волатильность; анти-leakage).
2.2 Протокол бэктестинга (rolling/expanding, recursive multi-step, горизонт 28, фолды).
2.3 **Формальное определение устойчивости** (двухуровневое: ранговая + точностная; критерий «практической устойчивости» из 4 условий — methodology §1) и **сводный индекс устойчивости** (точность × робастность).
2.4 Пертурбационные сценарии (seed/история/фичи/шум) и синтетические рыночные шоки (level/variance/supply/promo/trend), методика recovery (шок в окне прогноза, шаг восстановления).
2.5 Батарея статистической значимости (Diebold-Mariano с HLN, Wilcoxon, Friedman+Nemenyi с CD-диаграммой, bootstrap CI, power-analysis).
2.6 Вероятностный прогноз (квантильный GBM, split-conformal с гарантией покрытия, CRPS, PIT).
2.7 Анализ режимов (Markov-switching, CUSUM/бинсег) и дрейфа (PSI/KS).
2.8 Иерархическая реконсиляция MinT (OLS/WLS).

### `chapters/chapter3.tex` — Глава 3. Программная реализация конвейера
3.1 Архитектура и поток данных (диаграмма — словесно/схемой; конфиг-driven).
3.2 Слой данных и признаков (модули `src/data`, `src/features`).
3.3 Модели (`src/models`: base/baselines/ml/statistical/intermittent/ensemble/routing/factory).
3.4 Бэктестер и анализатор устойчивости (`src/evaluation/backtesting`, `src/stability`), параллелизм сценариев.
3.5 Отчётность, LaTeX-экспорт, воспроизводимость (provenance/версионирование, 45 артефактов).
3.6 Тестирование (110 тестов) и анти-leakage аудит. Ключевые фрагменты кода — в текст (≤½ стр.), основное — в Приложение.

### `chapters/chapter4.tex` — Глава 4. Результаты и анализ устойчивости
ВСЕ числа/таблицы/рисунки — из `facts.md` и `outputs/thesis_full/...`. По подразделам:
4.1 Сравнение моделей (model_comparison: RMSE/MAE/MASE; WRMSSE vs M5-бенчмарки).
4.2 Устойчивость к возмущениям: stability_summary (CV(RMSE), rank_std, worst-fold), сводный индекс (stability_index), формальный критерий (practical_stability) — кто «практически устойчив».
4.3 Шоки и восстановление (recovery_half_life, кривые), сегменты calm/volatile.
4.4 Статистическая значимость (DM, Wilcoxon, Friedman/Nemenyi + CD-диаграмма, bootstrap CI).
4.5 Вероятностный прогноз (pinball/coverage, conformal coverage, CRPS, PIT, калибровка).
4.6 Режимы (Markov, per-regime ошибка), дрейф (PSI/KS), MinT-реконсиляция.
4.7 Кросс-горизонт (horizon_ranks, эволюция рангов h∈{7,14,28}).
4.8 Обсуждение: главный вывод (точность ≠ устойчивость), ответ на цель.

### `chapters/conclusion.tex` — Заключение
Выводы по каждой из 4 задач (что сделано/получено), главный результат, практическая значимость, направления развития. `\unnumberedchapter{Заключение}`.

### `chapters/bibliography.tex` — Список использованных источников
Нумерованный `enumerate`, ГОСТ Р 7.0.100-2018, сначала рус., потом лат., потом интернет. ≥70% за 5 лет.

### `chapters/appendix.tex` — Приложения
`\prilozhenie{Заголовок}` для каждого. Прил. А — ключевые листинги (`\lstinputlisting`), Прил. Б — доп. таблицы/рисунки.

## Литература (фиксированная нумерация — использовать эти [N] в тексте)
Базовый список (агент bibliography расширит и оформит по ГОСТ; авторы глав ссылаются по этим номерам):
1. Hyndman R.J., Athanasopoulos G. Forecasting: principles and practice. 3rd ed. — OTexts, 2021.
2. Makridakis S., Spiliotis E., Assimakopoulos V. The M5 competition: results, findings, conclusions. // International Journal of Forecasting. — 2022.
3. Syntetos A.A., Boylan J.E. The accuracy of intermittent demand estimates. // International Journal of Forecasting. — 2005.
4. Teunter R.H., Syntetos A.A., Babai M.Z. Intermittent demand: linking forecasting to inventory obsolescence. // European Journal of Operational Research. — 2011.
5. Diebold F.X., Mariano R.S. Comparing predictive accuracy. // Journal of Business & Economic Statistics. — 1995.
6. Harvey D., Leybourne S., Newbold P. Testing the equality of prediction mean squared errors. // International Journal of Forecasting. — 1997.
7. Demsar J. Statistical comparisons of classifiers over multiple data sets. // Journal of Machine Learning Research. — 2006.
8. Koning A.J. et al. The M3 competition: statistical tests of the results. // International Journal of Forecasting. — 2005.
9. Wickramasuriya S.L., Athanasopoulos G., Hyndman R.J. Optimal forecast reconciliation (MinT). // Journal of the American Statistical Association. — 2019.
10. Hamilton J.D. A new approach to the economic analysis of nonstationary time series and the business cycle. // Econometrica. — 1989.
11. Lei J. et al. Distribution-free predictive inference for regression. // Journal of the American Statistical Association. — 2018.
12. Ke G. et al. LightGBM: a highly efficient gradient boosting decision tree. // NeurIPS. — 2017.
13. ГОСТ Р 7.0.100-2018. Библиографическая запись. Библиографическое описание. — М.: Стандартинформ, 2018.
(Авторы могут добавлять источники, продолжая нумерацию; держать в курсе bibliography-агента нельзя — поэтому новые ссылки помечать как [НОВЫЙ: ...] в тексте, чтобы свести вручную.)
