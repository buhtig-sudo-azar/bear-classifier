Litestar (ранее назывался Starlite) — это современный асинхронный веб-фреймворк на Python, созданный как более быстрая и масштабируемая альтернатива FastAPI для построения API и микросервисов вокруг ML-моделей.
Главное отличие Litestar от FastAPI заключается в его архитектуре: он не построен поверх Starlette и не привязан жёстко к одной библиотеке валидации (Pydantic), а использует собственный быстрый движок маршрутизации и сверхбыструю C-библиотеку msgspec для работы с JSON.

1. Как выглядит наш классификатор медведей на Litestar (server.py)

В отличие от Jupyter-ноутбука с Voilà, серверный модуль на Litestar загружает модель один раз при старте в оперативную память и затем мгновенно отвечает на HTTP-запросы в формате JSON.
python
import sys, pathlib, io
sys.modules['pathlib._local'] = pathlib

import torch
from PIL import Image
from torchvision import transforms
from litestar import Litestar, post
from litestar.datastructures import UploadFile
from litestar.enums import RequestEncodingType
from litestar.params import Body

# 1. Загружаем модель в RAM один раз при запуске сервера
learn_inf = torch.load('export.pkl', map_location='cpu', weights_only=False)
model = learn_inf.model.eval()
vocab = list(learn_inf.dls.vocab)

tfms = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 2. Обработчик POST-запроса на /predict (принимает файл картинки)
@post("/predict")
async def predict_bear(
    data: UploadFile = Body(media_type=RequestEncodingType.MULTI_PART)
) -> dict:
    img_bytes = await data.read()
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    
    x = tfms(img).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
        
    pred_idx = probs.argmax().item()
    return {
        "class": vocab[pred_idx],
        "confidence": round(probs[pred_idx].item(), 4)
    }

# 3. Сборка приложения
app = Litestar(route_handlers=[predict_bear])
Используйте код с осторожностью.
Как это запускается и тестируется на сервере:
1. Установка: pip install litestar uvicorn
2. Запуск: uvicorn server:app --host 0.0.0.0 --port 8000
3. Проверка из терминала (или из любого сайта / Telegram-бота):bash
curl -X POST http://localhost:8000/predict -F "data=@bear.jpg"
# Ответ сервера: {"class":"teddy","confidence":0.9601}
Используйте код с осторожностью.
Также из коробки доступна веб-страница для ручного тестирования в браузере по адресу http://localhost:8000/schema/swagger.

2. Чем Litestar отличается от FastAPI


Критерий	FastAPI	Litestar
Внутренняя база	Построен как надстройка над микрофреймворком Starlette.	Написан с нуля (независимый движок маршрутизации и ASGI).
Сериализация и валидация	Жёстко привязан к Pydantic (и стандартному json).	Поддерживает msgspec (написан на C, в 5–10 раз быстрее Pydantic), Pydantic v1/v2, dataclasses и attrs.
Производительность	Высокая, но упирается в накладные расходы Pydantic при больших объёмах JSON.	Заметно быстрее в бенчмарках (особенно при передаче больших массивов данных и эмбеддингов).
Стиль разработки	Функциональный (@app.get, @app.post), всё можно написать в одном файле за 2 минуты.	Объектно-ориентированный и декларативный (контроллеры, слои, строгие правила внедрения зависимостей Provide).
Встроенные инструменты	Минимализм: для кэширования, сессий, CORS или rate-limiting нужны сторонние пакеты.	Всё «из коробки»: встроенное кэширование (Redis/память), хранение сессий, WebSockets, OpenTelemetry.
Сообщество и порог входа	Огромное сообщество, тысячи готовых примеров для ML, самый низкий порог входа для новичков.	Сообщество меньше, документация строже, требуется чуть больше понимания архитектуры.


Что выбрать на практике

• Для старта, прототипов и большинства ML-сервисов проще взять FastAPI — под него больше готовых туториалов, а для одной картинки разница в 1–2 миллисекунды на уровне фреймворка незаметна на фоне ~40 мс работы самой нейросети.
• Для высоконагруженного продакшена (где через API гоняются гигабайты JSON, эмбеддинги или нужна строгая архитектура крупного бэкенда) лучше подходит Litestar за счёт скорости msgspec и встроенного кэширования.
Хочешь поднять этот server.py на Litestar прямо в текущем Codespace и отправить на него тестовый запрос через curl, или мы переходим к следующей главе курса fast.ai?
