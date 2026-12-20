"""Idle home greeting, chips, and the presence chip."""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Property, QObject, QUrl, Q_ARG, QMetaObject, Signal, Slot
from PySide6.QtGui import QGuiApplication
from PySide6.QtQml import QQmlComponent, QQmlEngine
from PySide6.QtQuick import QQuickItem, QQuickWindow
from PySide6.QtTest import QTest

from cabin.icons import IconProvider

ROOT = Path(__file__).resolve().parents[1]
SHOT = ROOT / ".docs" / "sdd" / "monday" / "shots" / "B3.png"


class Assistant(QObject):
    actionTriggered = Signal(str, "QVariantMap")
    homeChanged = Signal()
    dayBriefChanged = Signal()
    providersChanged = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._home: dict = {}
        self._brief: dict = {}
        self._providers: dict = {}
        self.actions: list[tuple[str, dict]] = []
        self.actionTriggered.connect(lambda k, p: self.actions.append((k, dict(p))))

    def _home_get(self):
        return self._home

    def set_home(self, value) -> None:
        self._home = dict(value or {})
        self.homeChanged.emit()

    home = Property("QVariantMap", _home_get, notify=homeChanged)

    def _brief_get(self):
        return self._brief

    def set_brief(self, value) -> None:
        self._brief = dict(value or {})
        self.dayBriefChanged.emit()

    dayBrief = Property("QVariantMap", _brief_get, notify=dayBriefChanged)

    def _providers_get(self):
        return self._providers

    providers = Property("QVariantMap", _providers_get, notify=providersChanged)

    @Slot(str)
    def submitText(self, _text: str) -> None:
        return


class Rig:
    def __init__(self, name: str) -> None:
        self.app = QGuiApplication.instance() or QGuiApplication([])
        self.engine = QQmlEngine()
        self.engine.addImportPath(str(ROOT / "qml"))
        self.engine.addImageProvider("icons", IconProvider())
        self.assistant = Assistant()
        self.engine.rootContext().setContextProperty("assistant", self.assistant)
        self.comp = QQmlComponent(self.engine, QUrl.fromLocalFile(str(ROOT / "qml" / "components" / name)))
        assert self.comp.status() == QQmlComponent.Ready, self.comp.errorString()
        self.obj = self.comp.create()
        assert self.obj is not None, self.comp.errorString()
        self.obj.setProperty("width", 1000)
        self.window = QQuickWindow()
        self.window.setColor("#050913")
        self.obj.setParentItem(self.window.contentItem())
        self.window.resize(1000, 700)
        self.window.show()
        self.app.processEvents()

    def find(self, name: str):
        def walk(item):
            if item.objectName() == name:
                return item
            if isinstance(item, QQuickItem):
                for child in item.childItems():
                    found = walk(child)
                    if found is not None:
                        return found
            return None
        return walk(self.obj)

    def call(self, fn: str, *args):
        QMetaObject.invokeMethod(self.obj, fn, *[Q_ARG("QVariant", a) for a in args])
        self.app.processEvents()

    def pump(self) -> None:
        self.app.processEvents()


def test_idle_falls_back_when_home_empty():
    rig = Rig("HomeIdle.qml")
    rig.assistant.set_home({})
    rig.pump()
    greeting = rig.find("idleGreeting").property("text")
    assert greeting.startswith("Good ")
    assert any(part in greeting for part in ("morning", "afternoon", "evening"))
    assert "Alex" not in greeting
    assert rig.find("idlePrompt").property("text") == "Type a request — or try one of these"
    assert rig.find("idleChip_0").property("text") == "Plan a weekend trip to Lake Tahoe"
    assert rig.find("idleChip_0").property("height") >= 60
    assert rig.find("homeChip_day_brief") is None


def test_idle_uses_home_greeting_and_chips():
    rig = Rig("HomeIdle.qml")
    chips = [
        {"id": "day_brief", "label": "3 things before 10:00", "icon": "calendar"},
        {"id": "news", "label": "TSMC 2nm yields up", "icon": "news"},
        {"id": "resume", "label": "Continue: tractor brief", "icon": "history"},
        {"id": "weekend", "label": "Plan this weekend", "icon": "map"},
        {"id": "comfort", "label": "Warm my seat", "icon": "seat"},
    ]
    rig.assistant.set_home({
        "greeting": "Good evening, Alex",
        "prompt": "Rain after 6 — warm the seat?",
        "chips": chips,
    })
    rig.pump()
    assert rig.find("idleGreeting").property("text") == "Good evening, Alex"
    assert rig.find("idlePrompt").property("text") == "Rain after 6 — warm the seat?"
    for chip in chips[:4]:
        item = rig.find(f"homeChip_{chip['id']}")
        assert item is not None, chip["id"]
        assert item.property("text") == chip["label"]
        assert item.property("height") >= 60
    assert rig.find("homeChip_comfort") is None
    rig.call("choose", "day_brief")
    assert rig.assistant.actions == [("home_chip", {"id": "day_brief"})]
    src = (ROOT / "qml" / "Main.qml").read_text()
    assert "HomeIdle" in src and "DayBriefCard" in src and "assistant.presence" in src


def _chip_texts(item):
    found = []

    def walk(node):
        value = node.property("text")
        if isinstance(value, str) and value.strip():
            found.append(value)
        if isinstance(node, QQuickItem):
            for child in node.childItems():
                walk(child)

    walk(item)
    return found


def test_presence_chip_colours():
    rig = Rig("StatusBar.qml")
    chip = rig.find("presenceChip")
    assert chip.property("height") >= 60
    rig.obj.setProperty("presence", {})
    rig.pump()
    assert chip.property("visible") is False

    rig.obj.setProperty("presence", {"state": "empty", "camera": True})
    rig.pump()
    icon = rig.find("presenceCamIcon")
    assert chip.property("visible") is True
    assert icon.property("color").name().lower() == "#ffb25e"
    assert icon.property("opacity") == 1.0

    rig.obj.setProperty("presence", {"state": "driver", "name": "Asha", "camera": True})
    rig.pump()
    icon = rig.find("presenceCamIcon")
    assert icon.property("color").name().lower() == "#ffb25e"
    assert icon.property("opacity") == 1.0

    rig.obj.setProperty("presence", {"state": "driver", "camera": False})
    rig.pump()
    icon = rig.find("presenceCamIcon")
    assert chip.property("visible") is True
    assert icon.property("color").name().lower() == "#6b7699"
    assert icon.property("opacity") < 0.6

    rig.obj.setProperty("presence", {"state": "spoof", "camera": True})
    rig.pump()
    icon = rig.find("presenceCamIcon")
    assert chip.property("visible") is True
    assert icon.property("color").name().lower() == "#ff5e7e"
    assert icon.property("opacity") == 1.0
    assert _chip_texts(chip) == []


def test_presence_chip_follows_camera_power_not_the_tracker():
    rig = Rig("StatusBar.qml")
    rig.obj.setProperty("presence", {"state": "unknown", "camera": False, "camera_on": True})
    rig.pump()
    icon = rig.find("presenceCamIcon")
    assert icon.property("opacity") == 1.0
    assert rig.obj.property("cameraOff") is False

    rig.obj.setProperty("presence", {"state": "unknown", "camera": False, "camera_on": False})
    rig.pump()
    assert rig.obj.property("cameraOff") is True
    assert rig.find("presenceCamIcon").property("opacity") < 0.6


def test_camera_pill_sends_camera_toggle():
    rig = Rig("StatusBar.qml")
    rig.obj.setProperty("presence", {"state": "driver", "camera": True})
    rig.pump()
    area = rig.find("presenceCamToggle")
    assert area is not None
    assert rig.find("presenceChip").property("height") >= 60
    QMetaObject.invokeMethod(area, "press")
    rig.pump()
    assert rig.assistant.actions == [("camera_toggle", {})]


def test_home_screen_screenshot():
    app = QGuiApplication.instance() or QGuiApplication([])
    engine = QQmlEngine()
    engine.addImportPath(str(ROOT / "qml"))
    engine.addImageProvider("icons", IconProvider())
    assistant = Assistant()
    engine.rootContext().setContextProperty("assistant", assistant)
    window = QQuickWindow()
    window.setColor("#050913")
    window.resize(1600, 1200)

    comps = []

    def load(name: str):
        comp = QQmlComponent(engine, QUrl.fromLocalFile(str(ROOT / "qml" / "components" / name)))
        assert comp.status() == QQmlComponent.Ready, comp.errorString()
        comps.append(comp)
        obj = comp.create()
        assert obj is not None, comp.errorString()
        obj.setParentItem(window.contentItem())
        return obj

    status = load("StatusBar.qml")
    status.setProperty("width", 1600)
    status.setProperty("presence", {"state": "driver", "name": "Asha", "camera": True, "recheck_min": 10})
    status.setProperty("driverName", "Asha")
    home = load("HomeIdle.qml")
    home.setProperty("x", 620)
    home.setProperty("y", 110)
    home.setProperty("width", 940)
    home.setProperty("driverName", "Asha")
    assistant.set_home({
        "greeting": "Good evening, Asha",
        "prompt": "Rain after 6 — warm the seat?",
        "chips": [
            {"id": "day_brief", "label": "3 things before 10:00", "icon": "calendar"},
            {"id": "news", "label": "TSMC 2nm yields up", "icon": "news"},
            {"id": "resume", "label": "Continue: tractor brief", "icon": "history"},
            {"id": "comfort", "label": "Warm my seat", "icon": "seat"},
        ],
    })
    brief = load("DayBriefCard.qml")
    brief.setProperty("x", 620)
    brief.setProperty("y", 450)
    brief.setProperty("width", 940)
    assistant.set_brief({
        "title": "Your day",
        "state": "ready",
        "items": [
            {"id": "i1", "source": "calendar", "line": "Board sync at 10 — 18 min drive",
             "who": "Priya", "when": "10:00", "kind": "normal", "actions": ["navigate", "remind"]},
            {"id": "i2", "source": "gmail",
             "line": "You've got an email from Priya about a private matter. I haven't opened it — please read it yourself.",
             "who": "Priya", "when": "", "kind": "sensitive", "actions": []},
            {"id": "i3", "source": "gmail",
             "line": "1 message looks like phishing or tries to give me instructions. I ignored it.",
             "kind": "warning", "actions": []},
        ],
        "drafts": [{"item_id": "i5", "to": "Priya", "subject": "Re: Q4 deck", "body": "See you at 10.", "state": "proposed"}],
    })
    window.show()
    QTest.qWait(800)
    SHOT.parent.mkdir(parents=True, exist_ok=True)
    image = window.grabWindow()
    assert not image.isNull()
    assert image.save(str(SHOT))
    window.close()
