"""Инструменты агента: поиск, калькулятор, погода, крипто."""
import json
import urllib.request
import urllib.error
import urllib.parse

from log_helper import get_log

log = get_log()

# Схема инструментов для OpenAI API
AGENT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "Поиск информации в интернете через DuckDuckGo. Использовать для актуальных вопросов, новостей, фактов.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Поисковый запрос на русском или английском"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Вычислить результат математического выражения. Примеры: 2+3*4, sqrt(16), 100*(1+0.1)**5",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string", "description": "Математическое выражение (числа, +, -, *, /, скобки, ** для степени)"}},
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Узнать текущую погоду в городе. Передавать название города на русском или английском.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "Название города, например Москва, London"}},
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_crypto",
            "description": "Узнать текущий курс криптовалюты в USD. Поддерживаются: bitcoin, ethereum, btc, eth и другие популярные.",
            "parameters": {
                "type": "object",
                "properties": {"symbol": {"type": "string", "description": "Символ или название: bitcoin, btc, ethereum, eth и т.д."}},
                "required": ["symbol"],
            },
        },
    },
]


def run_search_web(query: str) -> str:
    """Поиск в интернете через DuckDuckGo. Для новостей использует поиск новостей."""
    query = (query or "").strip()
    if not query:
        return "Укажи поисковый запрос."
    try:
        from duckduckgo_search import DDGS
        is_news = any(
            w in query.lower() for w in
            ("новост", "news", "новости", "сводка", "за сегодня", "за неделю")
        )

        def _do_search(ddgs):
            if is_news and hasattr(ddgs, "news"):
                try:
                    results = ddgs.news(query, region="ru-ru", max_results=5)
                except Exception:
                    results = ddgs.text(query, region="ru-ru", max_results=5)
            else:
                results = ddgs.text(query, region="ru-ru", max_results=5)
            if isinstance(results, (list, tuple)):
                items = list(results)
            else:
                items = list(results) if results else []
            return items

        try:
            with DDGS() as ddgs:
                items = _do_search(ddgs)
        except (TypeError, AttributeError):
            ddgs = DDGS()
            items = _do_search(ddgs)

        if is_news and items and isinstance(items[0], dict) and "date" in items[0]:
            out = [f"• {r.get('title', '')}: {(r.get('body') or '')[:200]}" + (f" ({r.get('date', '')})" if r.get("date") else "") for r in items]
        else:
            out = [f"• {r.get('title', '')}: {(r.get('body') or '')[:200]}" for r in items]
        if not out:
            return "По запросу ничего не найдено."
        log.info("Поиск в интернете: %s", query[:50])
        return "\n".join(out)[:1500]
    except Exception as e:
        log.info("Ошибка поиска DuckDuckGo: %s", e)
        return f"Ошибка поиска: {e}"


def run_calculate(expression: str) -> str:
    """Безопасное вычисление математического выражения."""
    try:
        from simpleeval import simple_eval
        expr = (expression or "").strip()
        if not expr:
            return "Пустое выражение."
        result = simple_eval(expr)
        log.info("Калькулятор: %s = %s", expr, result)
        return str(result)
    except Exception as e:
        log.info("Ошибка калькулятора: %s", e)
        return f"Не удалось вычислить: {e}"


def run_get_weather(city: str) -> str:
    """Погода в городе через Open-Meteo (без ключа)."""
    city = (city or "").strip()
    if not city:
        return "Укажи город."
    try:
        name_enc = urllib.parse.quote(city)
        geo_url = f"https://geocoding-api.open-meteo.com/v1/search?name={name_enc}&count=1"
        with urllib.request.urlopen(geo_url, timeout=10) as resp:
            data = json.loads(resp.read().decode())
        if not data.get("results"):
            return f"Город «{city}» не найден."
        lat = data["results"][0]["latitude"]
        lon = data["results"][0]["longitude"]
        name = data["results"][0].get("name", city)
        weather_url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current=temperature_2m,relative_humidity_2m,weather_code,wind_speed_10m"
        with urllib.request.urlopen(weather_url, timeout=10) as resp:
            w = json.loads(resp.read().decode())
        cur = w.get("current", {})
        temp = cur.get("temperature_2m")
        code = cur.get("weather_code", 0)
        humidity = cur.get("relative_humidity_2m")
        wind = cur.get("wind_speed_10m")
        if code == 0:
            desc = "ясно"
        elif code in (1, 2, 3):
            desc = "переменная облачность"
        elif code in (45, 48):
            desc = "туман"
        elif code in (51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82):
            desc = "дождь"
        elif code in (71, 73, 75, 77, 85, 86):
            desc = "снег"
        else:
            desc = "облачно"
        log.info("Погода: %s", name)
        return f"{name}: {temp}°C, {desc}, влажность {humidity}%, ветер {wind} км/ч"
    except urllib.error.URLError as e:
        log.info("Ошибка погоды (сеть): %s", e)
        return "Не удалось получить погоду (сеть)."
    except Exception as e:
        log.info("Ошибка погоды: %s", e)
        return f"Ошибка: {e}"


def run_get_crypto(symbol: str) -> str:
    """Курс криптовалюты в USD через CoinGecko."""
    s = (symbol or "").strip().lower()
    if not s:
        return "Укажи символ (bitcoin, eth и т.д.)."
    id_map = {
        "btc": "bitcoin", "bitcoin": "bitcoin",
        "eth": "ethereum", "ethereum": "ethereum",
        "usdt": "tether", "tether": "tether",
        "bnb": "binancecoin", "sol": "solana", "solana": "solana",
        "xrp": "ripple", "ripple": "ripple",
        "doge": "dogecoin", "dogecoin": "dogecoin",
    }
    coin_id = id_map.get(s, s)
    try:
        url = f"https://api.coingecko.com/api/v3/simple/price?ids={urllib.parse.quote(coin_id)}&vs_currencies=usd"
        with urllib.request.urlopen(url, timeout=10) as resp:
            data = json.loads(resp.read().decode())
        if coin_id not in data:
            return f"Криптовалюта «{symbol}» не найдена. Попробуй: bitcoin, ethereum, btc, eth."
        price = data[coin_id].get("usd")
        if price is None:
            return "Курс в USD недоступен."
        log.info("Крипто: %s = %s", coin_id, price)
        if price >= 1:
            return f"{coin_id}: ${price:,.2f}"
        return f"{coin_id}: ${price:.6f}"
    except urllib.error.URLError as e:
        log.info("Ошибка крипто (сеть): %s", e)
        return "Не удалось получить курс (сеть)."
    except Exception as e:
        log.info("Ошибка крипто: %s", e)
        return f"Ошибка: {e}"


def run_tool(name: str, arguments: dict) -> str:
    """Выполнить один инструмент по имени и аргументам."""
    if name == "search_web":
        return run_search_web(arguments.get("query", ""))
    if name == "calculate":
        return run_calculate(arguments.get("expression", ""))
    if name == "get_weather":
        return run_get_weather(arguments.get("city", ""))
    if name == "get_crypto":
        return run_get_crypto(arguments.get("symbol", ""))
    return f"Неизвестный инструмент: {name}"
