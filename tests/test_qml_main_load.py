"""Main.qml (with CameraPanel and the vehicle panel behind their Loaders) loads offscreen with no QML warnings."""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QCoreApplication, QObject, QtMsgType, QUrl, qInstallMessageHandler
from PySide6.QtGui import QGuiApplication
from PySide6.QtQml import QQmlApplicationEngine

import cabin.nav.live_map  # noqa: F401  registers MapFrame
from cabin.avatar import load_rig
from cabin.controller import AssistantController
from cabin.icons import IconProvider
from cabin.nav.live_map import NovaMapProvider
from cabin.services.face_preview import FacePreviewProvider
from cabin.services.cabin_cam import CabinCamBridge, CabinCamFeed, CabinCamProvider
from cabin.telemetry.qt import make as make_diagnostics

ROOT = Path(__file__).resolve().parents[1]


async def _no_frame():
    return None


def _load(capture: list[str]):
    app = QGuiApplication.instance() or QGuiApplication([])
    feed = CabinCamFeed(lambda: None, None)
    bridge = CabinCamBridge(feed, spawn=None, vlm_fn=lambda: None, frame_fn=_no_frame, speed_kmh_fn=lambda: 0.0)
    ctrl = AssistantController()
    engine = QQmlApplicationEngine()
    engine.addImageProvider("icons", IconProvider())
    engine.addImageProvider("cabincam", CabinCamProvider(feed))
    engine.addImageProvider("novamap", NovaMapProvider())
    engine.addImageProvider("facepreview", FacePreviewProvider(None))
    ctx = engine.rootContext()
    ctx.setContextProperty("assistant", ctrl)
    ctx.setContextProperty("cabinCam", bridge)
    ctx.setContextProperty("showPerf", False)
    ctx.setContextProperty("diagnostics", make_diagnostics(None))
    ctx.setContextProperty("perfLog", False)
    ctx.setContextProperty("driverName", "Driver")
    ctx.setContextProperty("avatarRig", load_rig(ROOT / "assets" / "avatar"))
    engine.warnings.connect(lambda ws: capture.extend(w.toString() for w in ws))
    engine.load(QUrl.fromLocalFile(str(ROOT / "qml" / "Main.qml")))
    app.processEvents()
    return app, engine, ctrl, bridge


def test_main_qml_loads_without_qml_warnings():
    messages: list[str] = []

    def handler(mode, _ctx, message):
        if mode in (QtMsgType.QtWarningMsg, QtMsgType.QtCriticalMsg, QtMsgType.QtFatalMsg):
            messages.append(message)

    previous = qInstallMessageHandler(handler)
    try:
        warnings: list[str] = []
        app, engine, ctrl, bridge = _load(warnings)
        assert engine.rootObjects(), warnings or messages
        # open the camera panel through its bridge so its Loader instantiates CameraPanel.qml inside Main.qml
        bridge.toggle()
        app.processEvents()
        assert bridge.open is True
        assert warnings == [] and messages == []
        root = engine.rootObjects()[0]
        root.deleteLater()
        engine.collectGarbage()
        QCoreApplication.processEvents()
    finally:
        qInstallMessageHandler(previous)


def test_opening_one_panel_closes_the_other():
    messages: list[str] = []
    app, engine, ctrl, bridge = _load(messages)
    actions: list[str] = []
    ctrl.actionTriggered.connect(lambda key, _p: actions.append(key))
    try:
        ctrl.apply("vehicle_panel", {"open": True})
        app.processEvents()
        bridge.setOpen(True)                       # camera opens over the open vehicle panel
        app.processEvents()
        assert actions == ["vss_panel_toggle"] and bridge.open is True

        actions.clear()
        ctrl.apply("vehicle_panel", {"open": False})
        bridge.setOpen(True)
        ctrl.apply("vehicle_panel", {"open": True})  # vehicle panel opens over the open camera panel
        app.processEvents()
        assert bridge.open is False and actions == []
        assert messages == []
    finally:
        engine.rootObjects()[0].deleteLater()
        engine.collectGarbage()
        QCoreApplication.processEvents()


def test_dock_camera_key_opens_the_panel_and_paints_a_frame():
    from PySide6.QtCore import QObject
    from PySide6.QtQuick import QQuickItem

    messages: list[str] = []
    app, engine, ctrl, bridge = _load(messages)
    try:
        root = engine.rootObjects()[0]
        dock = next(o for o in root.findChildren(QObject) if o.metaObject().indexOfSignal("appSelected(int,QString)") >= 0)
        assert root.findChild(QQuickItem, "feedFrame") is None      # Loader inactive while closed
        dock.appSelected.emit(0, "camera")
        app.processEvents()
        assert bridge.open is True
        feed = root.findChild(QQuickItem, "feedFrame")
        assert feed is not None and feed.property("width") > 0 and feed.property("visible") is True
        assert root.findChild(QQuickItem, "preview").property("source").toString().startswith("image://cabincam/")
        dock.appSelected.emit(0, "camera")
        app.processEvents()
        assert bridge.open is False
        assert messages == []
    finally:
        engine.rootObjects()[0].deleteLater()
        engine.collectGarbage()
        QCoreApplication.processEvents()
