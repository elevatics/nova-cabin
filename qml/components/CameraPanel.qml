import QtQuick
import ".."

// Cabin camera tab: live preview with a status HUD and scene-box overlay on the left, the Cabin-Eye chips and
// the latest structured answer on the right. Preview frames are fetched only while this panel is shown.
Item {
    id: root
    readonly property var presence: assistant.presence || ({})
    readonly property var answer: cabinCam.answer || ({})
    readonly property var answerObjects: root.answer.objects || []
    readonly property string driverName: {
        var p = root.presence
        return ((p.state === "driver" || p.state === "someone") && p.name) ? String(p.name) : ""
    }
    readonly property bool cameraOff: root.presence.camera_on === undefined ? root.presence.camera === false
                                                                          : root.presence.camera_on === false
    readonly property real leftShare: 0.68
    readonly property int gap: 28
    property int frameSeq: 0
    property real fps: 0
    property int frameAgeMs: -1

    readonly property var chips: [
        { key: "rear_seat", label: "Rear Seat" },
        { key: "seat_items", label: "Seat Items" },
        { key: "driver_holding", label: "Driver Holding" },
        { key: "scene_scan", label: "Scene Scan" }
    ]

    function boxColor(label) {
        var l = String(label).toLowerCase()
        if (l.indexOf("driver") >= 0) return Theme.action
        if (l.indexOf("passenger") >= 0 || l.indexOf("person") >= 0 || l.indexOf("face") >= 0) return Theme.accentHi
        return Theme.accentCyan
    }

    Rectangle {
        anchors.fill: parent
        color: Qt.rgba(0.02, 0.04, 0.09, 0.72)
        MouseArea { anchors.fill: parent; onClicked: cabinCam.setOpen(false) }
    }

    GlassPanel {
        anchors.fill: parent
        topTint: Qt.rgba(0.14, 0.20, 0.44, 0.90)
        bottomTint: Qt.rgba(0.06, 0.09, 0.22, 0.94)

        MouseArea { anchors.fill: parent }

        Item {
            id: content
            anchors.fill: parent
            anchors.margins: 28

            Row {
                id: header
                width: parent.width; height: 54; spacing: 18
                Icon { name: "video"; size: 38; anchors.verticalCenter: parent.verticalCenter; color: Theme.action }
                Text {
                    anchors.verticalCenter: parent.verticalCenter
                    text: "Cabin Camera"
                    font.family: Theme.familyDisplay; font.pixelSize: Theme.fsLead; font.weight: Font.DemiBold
                    color: Theme.text
                }
            }
            PillButton {
                anchors.right: parent.right; anchors.top: parent.top
                height: 54; text: "Close"
                onClicked: cabinCam.setOpen(false)
            }

            // ── left: live feed ─────────────────────────────────
            Item {
                id: leftPane
                anchors.left: parent.left; anchors.top: header.bottom; anchors.topMargin: 18
                width: Math.round((content.width - root.gap) * root.leftShare)
                height: content.height - header.height - 18

                Rectangle {
                    id: feedFrame
                    objectName: "feedFrame"
                    width: parent.width
                    height: Math.min(Math.round(width * 9 / 16), parent.height)
                    radius: Theme.radiusInset
                    color: "#0B1020"; border.width: 1; border.color: Theme.hairline
                    clip: true

                    Image {
                        id: preview
                        objectName: "preview"
                        anchors.fill: parent
                        asynchronous: false
                        cache: false
                        fillMode: Image.PreserveAspectFit
                        visible: !root.cameraOff
                        source: ""
                    }
                    Timer {
                        objectName: "frameTimer"
                        interval: 100
                        running: root.visible && cabinCam.open && !root.cameraOff
                        repeat: true
                        triggeredOnStart: true
                        onTriggered: {
                            var id = cabinCam.frameId()
                            if (id !== root.frameSeq) { root.frameSeq = id; preview.source = "image://cabincam/" + id }
                        }
                    }
                    Timer {
                        objectName: "statsTimer"
                        interval: 500
                        running: root.visible && cabinCam.open && !root.cameraOff
                        repeat: true
                        triggeredOnStart: true
                        onTriggered: {
                            var s = cabinCam.previewStats()
                            root.fps = s.fps
                            root.frameAgeMs = s.ageMs
                        }
                    }

                    // Box layer: exactly the painted image rectangle, so normalized boxes never drift.
                    Item {
                        id: boxLayer
                        objectName: "boxLayer"
                        visible: !root.cameraOff && !cabinCam.busy && preview.status === Image.Ready
                        x: Math.round((preview.width - preview.paintedWidth) / 2)
                        y: Math.round((preview.height - preview.paintedHeight) / 2)
                        width: preview.paintedWidth
                        height: preview.paintedHeight

                        Repeater {
                            model: root.answerObjects
                            Rectangle {
                                id: box
                                required property int index
                                required property var modelData
                                readonly property var b: modelData.box
                                readonly property color tone: root.boxColor(modelData.label)
                                objectName: "box_" + index
                                x: b[0] * boxLayer.width
                                y: b[1] * boxLayer.height
                                width: (b[2] - b[0]) * boxLayer.width
                                height: (b[3] - b[1]) * boxLayer.height
                                radius: 10
                                color: Qt.rgba(tone.r, tone.g, tone.b, 0.08)
                                border.width: 2; border.color: tone

                                Rectangle {
                                    objectName: "boxChip_" + box.index
                                    readonly property bool above: box.y >= height
                                    x: 0
                                    y: above ? -height : 0
                                    height: 30; width: chipText.implicitWidth + 20
                                    radius: 8
                                    color: box.tone
                                    Text {
                                        id: chipText
                                        anchors.centerIn: parent
                                        text: box.modelData.label + "  " + Math.round(box.modelData.confidence * 100) + "%"
                                        font.family: Theme.family; font.pixelSize: 18; font.weight: Font.DemiBold
                                        color: "#0B1020"
                                    }
                                }
                            }
                        }
                    }

                    // HUD
                    Rectangle {
                        id: hud
                        anchors.left: parent.left; anchors.right: parent.right; anchors.top: parent.top
                        height: 64
                        gradient: Gradient {
                            GradientStop { position: 0.0; color: Qt.rgba(0.02, 0.04, 0.09, 0.82) }
                            GradientStop { position: 1.0; color: "transparent" }
                        }
                        Row {
                            anchors.left: parent.left; anchors.leftMargin: 18; anchors.top: parent.top; anchors.topMargin: 14
                            spacing: 14
                            Rectangle {
                                objectName: "statePill"
                                height: 36; radius: 18; width: pillRow.implicitWidth + 28
                                color: root.cameraOff ? Qt.rgba(1, 0.37, 0.49, 0.22) : Qt.rgba(0.30, 1, 0.71, 0.18)
                                border.width: 1
                                border.color: root.cameraOff ? Theme.alert : Theme.ok
                                Row {
                                    id: pillRow
                                    anchors.centerIn: parent; spacing: 8
                                    Rectangle { width: 10; height: 10; radius: 5; anchors.verticalCenter: parent.verticalCenter
                                                color: root.cameraOff ? Theme.alert : Theme.ok }
                                    Text {
                                        objectName: "statePillText"
                                        text: root.cameraOff ? "MUTED" : "LIVE"
                                        font.family: Theme.family; font.pixelSize: 18; font.weight: Font.DemiBold
                                        color: Theme.text
                                    }
                                }
                            }
                            Text {
                                objectName: "statsText"
                                anchors.verticalCenter: parent.verticalCenter
                                visible: !root.cameraOff
                                text: root.frameAgeMs < 0 ? "no frames"
                                      : (root.fps.toFixed(0) + " fps  ·  " + root.frameAgeMs + " ms")
                                font.family: Theme.family; font.pixelSize: 18; color: Theme.textDim
                            }
                        }
                        Rectangle {
                            objectName: "driverBadge"
                            anchors.right: parent.right; anchors.rightMargin: 18; anchors.top: parent.top; anchors.topMargin: 14
                            height: 36; radius: 18; width: badgeRow.implicitWidth + 28
                            color: Qt.rgba(0.30, 0.36, 0.70, 0.30); border.width: 1; border.color: Theme.hairlineHi
                            Row {
                                id: badgeRow
                                anchors.centerIn: parent; spacing: 8
                                Rectangle { width: 10; height: 10; radius: 5; anchors.verticalCenter: parent.verticalCenter
                                            color: root.driverName === "" ? Theme.textFaint : Theme.ok }
                                Text {
                                    objectName: "driverBadgeText"
                                    text: root.driverName === "" ? "Unverified" : "Driver: " + root.driverName
                                    font.family: Theme.family; font.pixelSize: 18; font.weight: Font.Medium
                                    color: Theme.text
                                }
                            }
                        }
                    }

                    Text {
                        anchors.centerIn: parent
                        visible: root.cameraOff
                        text: "Camera is off"
                        font.family: Theme.family; font.pixelSize: Theme.fsBody; color: Theme.textDim
                    }
                }
            }

            // ── right: chips and inference card ─────────────────
            Item {
                id: rightPane
                anchors.left: leftPane.right; anchors.leftMargin: root.gap
                anchors.right: parent.right
                anchors.top: leftPane.top; anchors.bottom: parent.bottom

                Text {
                    id: askLabel
                    text: "Ask the cabin"
                    font.family: Theme.family; font.pixelSize: Theme.fsCaption; color: Theme.textDim
                }
                Grid {
                    id: chipGrid
                    anchors.top: askLabel.bottom; anchors.topMargin: 12
                    columns: 2; spacing: 12
                    Repeater {
                        model: root.chips
                        PillButton {
                            required property var modelData
                            readonly property bool active: cabinCam.busy && cabinCam.activeChip === modelData.key
                            objectName: "chip_" + modelData.key
                            width: Math.floor((rightPane.width - chipGrid.spacing) / 2)
                            text: active ? "Looking…" : modelData.label
                            enabled: !cabinCam.busy && (modelData.key !== "scene_scan" || !assistant.isDriving)
                            opacity: active ? 1 : (enabled ? 1 : 0.45)
                            onClicked: cabinCam.ask(modelData.key)
                        }
                    }
                }

                GlassPanel {
                    objectName: "inferenceCard"
                    anchors.top: chipGrid.bottom; anchors.topMargin: 22
                    anchors.left: parent.left; anchors.right: parent.right; anchors.bottom: parent.bottom
                    radius: Theme.radiusInset

                    Column {
                        anchors.fill: parent; anchors.margins: 22; spacing: 12
                        Text {
                            objectName: "cardTitle"
                            text: cabinCam.busy ? "Looking…" : (root.answer.chip || "Latest answer")
                            font.family: Theme.family; font.pixelSize: Theme.fsCaption; color: Theme.textDim
                        }
                        Text {
                            objectName: "cardSummary"
                            width: parent.width
                            text: cabinCam.busy ? "" : (root.answer.summary || "Tap a question to look around the cabin.")
                            wrapMode: Text.WordWrap; maximumLineCount: 4; elide: Text.ElideRight
                            textFormat: Text.PlainText
                            font.family: Theme.familyDisplay; font.pixelSize: Theme.fsLead; color: Theme.text
                        }
                        Flow {
                            objectName: "cardObjects"
                            width: parent.width; spacing: 8
                            visible: !cabinCam.busy
                            Repeater {
                                model: cabinCam.busy ? [] : root.answerObjects
                                Rectangle {
                                    required property var modelData
                                    height: 34; radius: 17; width: objText.implicitWidth + 26
                                    color: Qt.rgba(0.30, 0.36, 0.70, 0.20)
                                    border.width: 1; border.color: root.boxColor(modelData.label)
                                    Text {
                                        id: objText
                                        anchors.centerIn: parent
                                        text: modelData.label + "  " + Math.round(modelData.confidence * 100) + "%"
                                        font.family: Theme.family; font.pixelSize: 18; color: Theme.text
                                    }
                                }
                            }
                        }
                    }
                    Text {
                        objectName: "cardMeta"
                        anchors.left: parent.left; anchors.leftMargin: 22
                        anchors.bottom: parent.bottom; anchors.bottomMargin: 18
                        visible: !cabinCam.busy && Number(root.answer.latency_ms) > 0
                        text: root.answer.latency_ms + " ms  ·  " + root.answer.ts
                        font.family: Theme.family; font.pixelSize: 18; color: Theme.textFaint
                    }
                }
            }
        }
    }
}
