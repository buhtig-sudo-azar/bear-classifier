# bear-classifier
# bear-classifier

Тестовый проект: классификатор медведей (`grizzly`, `black`, `teddy`) на fastai. Модель обучена в Google Colab и развёрнута как веб-приложение на Binder через Voilà.

[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/buhtig-sudo-azar/bear-classifier/main?urlpath=%2Fvoila%2Frender%2Fbear_app.ipynb)

## Схема развёртывания

Colab (обучение, `export.pkl`) → GitHub (репозиторий с моделью и блокнотом) → Binder (сборка окружения) → Voilà (веб-страница из блокнота).

## Файлы в репозитории

- `export.pkl` — обученная модель (~45 МБ)
- `bear_app.ipynb` — блокнот приложения: загрузка картинки и предсказание
- `requirements.txt` — зависимости для Binder
- `README.md` — описание

## 1. Экспорт модели в Colab

В блокноте с обученной моделью сохранить её в один файл:

```python
learn.export('export.pkl')
```

Файл появится в рабочей папке Colab.

## 2. Репозиторий на GitHub

1. Создать на GitHub репозиторий `bear-classifier` (ветка `main`).
2. В Colab клонировать его:

```bash
git clone [https://github.com/buhtig-sudo-azar/bear-classifier](https://github.com/buhtig-sudo-azar/bear-classifier) /content/bear-classifier
```

3. Скопировать `export.pkl` в папку `/content/bear-classifier`.
4. Настроить имя и почту для коммитов, если Git попросит:

```bash
git config --global user.name "ИМЯ"
git config --global user.email "ПОЧТА"
```

5. Закоммитить и отправить файл:

```bash
cd /content/bear-classifier
git add export.pkl
git commit -m "Add trained model export.pkl"
git push
```

Для `git push` GitHub требует токен доступа (Personal Access Token), а не пароль. Токен нельзя записывать в файлы и в README. После отправки убрать токен из адреса remote (`git remote -v` должен показывать чистый URL без секрета) и удалить токен на GitHub в Settings → Developer settings → Personal access tokens.

## 3. Файл зависимостей

Binder собирает окружение по `requirements.txt` в корне репозитория. Версии взяты из Colab, где обучалась модель, чтобы `export.pkl` читался теми же библиотеками:

