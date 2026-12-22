"""Client Telegram facultatif du parcours Maintenance."""

from base64 import b64encode
import json
import os
import time

import httpx

from maintenance_demo import ACCOUNTS

PHOTO_LIMIT = 8 * 1024 * 1024


class TelegramBot:
    def __init__(self, telegram, backend, token, chat_id):
        self.telegram = telegram
        self.backend = backend
        self.file_prefix = f"https://api.telegram.org/file/bot{token}/"
        self.chat_id = chat_id
        self.draft = None

    def telegram_call(self, method, **payload):
        response = self.telegram.post(method, json=payload)
        response.raise_for_status()
        data = response.json()
        if not data.get("ok"):
            raise RuntimeError("Appel Telegram refusé.")
        return data["result"]

    def send(self, message, buttons=None):
        for start in range(0, len(message), 3500):
            payload = {"chat_id": self.chat_id, "text": message[start:start + 3500],
                       "link_preview_options": {"is_disabled": True}}
            if buttons and start + 3500 >= len(message):
                payload["reply_markup"] = {"inline_keyboard": [buttons]}
            self.telegram_call("sendMessage", **payload)

    def get_photo(self, photo):
        item = self.telegram_call("getFile", file_id=photo["file_id"])
        if item.get("file_size", 0) > PHOTO_LIMIT:
            raise ValueError("La photo dépasse 8 Mo.")
        path = item["file_path"]
        if not path or path.startswith("/") or any(part == ".." for part in path.split("/")):
            raise ValueError("Le fichier est indisponible.")
        data = bytearray()
        with self.telegram.stream("GET", self.file_prefix + path) as response:
            response.raise_for_status()
            for chunk in response.iter_bytes():
                data.extend(chunk)
                if len(data) > PHOTO_LIMIT:
                    raise ValueError("La photo dépasse 8 Mo.")
        return b64encode(data).decode()

    def handle_message(self, message):
        chat = message.get("chat", {})
        if chat.get("id") != self.chat_id or chat.get("type") != "private":
            return
        text = message.get("text") or message.get("caption") or ""
        if text == "/start":
            self.send("MaintiDoc · maintenance. Envoie une question ou une photo. Exemple : P100 affiche E17.")
            return
        photos = message.get("photo") or []
        if not text and not photos:
            return
        payload = {"question": text}
        if photos:
            payload["photo_base64"] = self.get_photo(photos[-1])
        response = self.backend.post("maintenance/ask", json=payload)
        response.raise_for_status()
        result = response.json()
        lines = [result["answer"]]
        for source in result.get("sources", []):
            lines.append(f"{source['document_id']} · page {source['page']} · {source['type']}")
        if "history" in result:
            lines.append("Historique")
            lines.extend(f"{item['date']} · {item['intervention']}" for item in result["history"])
        if "tickets" in result:
            lines.append("Tickets ouverts")
            lines.extend(f"{item['ticket_id']} · {item['title']}" for item in result["tickets"])
            if not result["tickets"]:
                lines.append("Aucun ticket ouvert.")
        self.send("\n".join(lines))
        action = result.get("ticket_action") or {}
        if action.get("status") == "pending":
            self.draft = action["draft"]
            draft = self.draft
            self.send(f"Brouillon · {draft['equipment_id']}\n\n{draft['title']}\n\n{draft['description']}", [
                {"text": "Approuver", "callback_data": f"approve:{draft['draft_id']}"},
                {"text": "Annuler", "callback_data": f"cancel:{draft['draft_id']}"},
            ])

    def handle_callback(self, callback):
        chat = callback.get("message", {}).get("chat", {})
        if (callback.get("from", {}).get("id") != self.chat_id or chat.get("id") != self.chat_id
                or chat.get("type") != "private"):
            return
        action, _, draft_id = callback.get("data", "").partition(":")
        if action not in ("approve", "cancel") or not self.draft or draft_id != self.draft["draft_id"]:
            self.telegram_call("answerCallbackQuery", callback_query_id=callback["id"], text="Brouillon indisponible.")
            return
        self.telegram_call("answerCallbackQuery", callback_query_id=callback["id"])
        response = self.backend.post(f"maintenance/tickets/{action}", json=self.draft)
        response.raise_for_status()
        result = response.json()
        if result["status"] == "created":
            self.send(f"Ticket créé · {result['ticket']['ticket_id']}")
        elif result["status"] == "cancelled":
            self.send("Brouillon annulé.")
        else:
            self.send(result.get("message") or "Brouillon indisponible.")
            return
        self.draft = None

    def poll(self):
        offset = 0
        while True:
            try:
                updates = self.telegram_call("getUpdates", offset=offset, timeout=25,
                                             allowed_updates=["message", "callback_query"])
                for update in updates:
                    offset = update["update_id"] + 1
                    try:
                        if "message" in update:
                            self.handle_message(update["message"])
                        if "callback_query" in update:
                            self.handle_callback(update["callback_query"])
                    except (ValueError, RuntimeError, httpx.HTTPError):
                        print("Une demande Telegram a échoué. Vérifiez les services locaux.", flush=True)
            except (RuntimeError, httpx.HTTPError):
                print("Telegram indisponible. Nouvelle tentative dans cinq secondes.", flush=True)
                time.sleep(5)


def main():
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "")
    group = os.environ.get("TELEGRAM_GROUP", "pompes")
    if not token or not chat_id.isdecimal() or int(chat_id) <= 0:
        raise SystemExit("Configurer TELEGRAM_BOT_TOKEN et TELEGRAM_CHAT_ID pour un chat privé.")
    accounts = json.loads(ACCOUNTS.read_text(encoding="utf-8"))
    if group not in accounts:
        raise SystemExit("Groupe Telegram inconnu.")
    with httpx.Client(base_url=f"https://api.telegram.org/bot{token}/", timeout=35) as telegram:
        with httpx.Client(base_url=os.environ.get("MAINTIDOC_API_URL", "http://127.0.0.1:8768/"),
                          headers={"Authorization": f"Bearer {accounts[group]}"}, timeout=200) as backend:
            TelegramBot(telegram, backend, token, int(chat_id)).poll()


if __name__ == "__main__":
    main()
