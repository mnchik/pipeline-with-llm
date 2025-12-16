# LLM Ticket Classifier (Gemini API)

Простой пайплайн: берём список обращений пользователей, затем отправляем каждое обращение в Gemini и получаем **категорию** (3 класса) и **тональность**, сохраняем результат в **JSON или CSV**.

## 1) Требования

- Python 3.9+
- Gemini API key (бесплатно через Google AI Studio)

Установка зависимостей:

```bash
pip install -r requirements.txt
```

## 2) Настройка ключа

Создай ключ в Google AI Studio и задай переменную окружения `GEMINI_API_KEY`.

### macOS / Linux

```bash
export GEMINI_API_KEY="YOUR_KEY"
```

### Windows PowerShell

```powershell
setx GEMINI_API_KEY "YOUR_KEY"
```

(после `setx` открой новый терминал)

Опционально можно положить ключ в `.env` (для локальной разработки):

```bash
cp .env.example .env
# и впиши ключ
```

## 3) Запуск

### JSON (по умолчанию)

```bash
python classify_tickets.py --out results.json
```

### CSV

```bash
python classify_tickets.py --format csv --out results.csv
```

### Параметры

```bash
python classify_tickets.py --help
```

Полезно:
- `--model` — поменять модель (по умолчанию `gemini-2.5-flash`)
- `--retries` — число повторов при ошибках
- `--dry-run` — не вызывать LLM (заполнит заглушками), чтобы проверить пайплайн/выгрузку

## 4) Что лежит в выводе

Каждая запись:

- `id` — id обращения
- `text` — исходный текст
- `category` — одна из: `Order`, `Tech`, `Billing`
- `sentiment` — одна из: `positive`, `neutral`, `negative`, `mixed`
- `urgency` — `low` / `medium` / `high`
- `confidence` — 0..1
- `error` — если запрос к модели упал (ключ/квота/500/и т.д.)
