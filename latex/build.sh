#!/usr/bin/env bash
# Сборка всех PDF магистерской и практики (XeLaTeX, 3 прохода для перекрёстных ссылок).
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
build() { # dir file
  ( cd "$HERE/$1" && for i in 1 2 3; do xelatex -interaction=nonstopmode -halt-on-error "$2.tex" >/dev/null; done && echo "OK: $1/$2.pdf" )
}
build diplom main          # магистерская диссертация
build diplom kompetentsii  # таблица компетенций
build diplom kharakteristika
build diplom zayavlenie
build diplom soglasie
build praktika main        # отчёт по НИР
build praktika zadanie     # индивидуальное задание
build praktika dnevnik     # дневник практики
echo "Готово."
