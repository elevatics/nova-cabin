import QtQuick
import ".."

// Cabin camera tab: live preview, driver badge, and quick scene questions. Preview frames are fetched only
// while this panel is shown.
Item {
    id: root
    readonly property var presence: assistant.presence || ({})
    readonly property var answer: cabinCam.answer || ({})
    readonly property string driverLabel: {
        var p = root.presence
        if ((p.state === "driver" || p.state === "someone") && p.name) return String(p.name)
        if (p.state === "unknown") return "Unlinked face"
        return "No driver"
    }
    readonly property bool cameraOff: root.presence.camera === false
    property int frameSeq: 0

    readonly property var chips: [
        { key: "rear_seat", label: "Rear Seat" },
        { key: "seat_items", label: "Seat Items" },
        { key: "driver_holding", label: "Driver Holding" },
        { key: "scene_scan", label: "Scene Scan" }
    ]

    Rectangle {
        anchors.fill: parent
        color: Qt.rgba(0.02, 0.04, 0.09, 0.72)
        MouseArea { anchors.fill: parent; onClicked: cabinCam.setOpen(false) }
    }

    GlassPanel {
        anchors.centerIn: parent
        width: Math.min(parent.width - 80, 1400)
        height: 640
        topTint: Qt.rgba(0.14, 0.20, 0.44, 0.90)
        bottomTint: Qt.rgba(0.06, 0.09, 0.22, 0.94)

        MouseArea { anchors.fill: parent }

        Item {
            anchors.fill: parent
            anchors.margins: 32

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
                Rectangle {
                    objectName: "driverBadge"
                    anchors.verticalCenter: parent.verticalCenter
                    height: 40; radius: 20; width: badgeRow.implicitWidth + 32
                    color: Qt.rgba(0.30, 0.36, 0.70, 0.18); border.width: 1; border.color: Theme.hairlineHi
                    Row {
                        id: badgeRow
                        anchors.centerIn: parent; spacing: 10
                        Rectangle {
                            width: 12; height: 12; radius: 6; anchors.verticalCenter: parent.verticalCenter
                            color: root.driverLabel === "No driver" ? Theme.textFaint : Theme.ok
                        }
                        Text {
                            objectName: "driverBadgeText"
                            text: root.driverLabel + "  ·  F455 " + (root.presence.f455 === false ? "offline" : "linked")
                            font.family: Theme.family; font.pixelSize: Theme.fsCaption; color: Theme.text
                        }
                    }
                }
            }

            PillButton {
                anchors.right: parent.right; anchors.top: parent.top
                height: 54; text: "Close"
                onClicked: cabinCam.setOpen(false)
            }

            Rectangle {
                id: previewFrame
                anchors.left: parent.left; anchors.top: header.bottom; anchors.topMargin: 24
                width: 800; height: 450; radius: Theme.radiusInset
                color: "#0B1020"; border.width: 1; border.color: Theme.hairline
                clip: true

                Image {
                    id: preview
                    anchors.fill: parent
                    asynchronous: false
                    cache: false
                    fillMode: Image.PreserveAspectCrop
                    visible: !root.cameraOff
                    source: ""
                }
                Timer {
                    interval: 100
                    running: root.visible && cabinCam.open && !root.cameraOff
                    repeat: true
                    triggeredOnStart: true
                    onTriggered: { root.frameSeq += 1; preview.source = "image://cabincam/" + root.frameSeq }
                }
                Text {
                    anchors.centerIn: parent
                    visible: root.cameraOff
                    text: "Camera is off"
                    font.family: Theme.family; font.pixelSize: Theme.fsBody; color: Theme.textDim
                }
            }

            Column {
                anchors.left: previewFrame.right; anchors.leftMargin: 32
                anchors.right: parent.right; anchors.top: header.bottom; anchors.topMargin: 24
                spacing: 20

                Text {
                    text: "Ask the cabin"
                    font.family: Theme.family; font.pixelSize: Theme.fsCaption; color: Theme.textDim
                }
                Grid {
                    columns: 2; spacing: 14
                    Repeater {
                        model: root.chips
                        PillButton {
                            required property var modelData
                            objectName: "chip_" + modelData.key
                            width: 240
                            text: modelData.label
                            enabled: !cabinCam.busy && (modelData.key !== "scene_scan" || !assistant.isDriving)
                            onClicked: cabinCam.ask(modelData.key)
                        }
                    }
                }
                GlassPanel {
                    width: parent.width; height: 200; radius: Theme.radiusInset
                    Column {
                        anchors.fill: parent; anchors.margins: 22; spacing: 10
                        Text {
                            text: cabinCam.busy ? "Looking…" : (root.answer.chip || "Answer")
                            font.family: Theme.family; font.pixelSize: Theme.fsCaption; color: Theme.textDim
                        }
                        Text {
                            width: parent.width
                            text: cabinCam.busy ? "" : (root.answer.text || "Tap a question to look around the cabin.")
                            wrapMode: Text.WordWrap; maximumLineCount: 4; elide: Text.ElideRight
                            textFormat: Text.PlainText
                            font.family: Theme.familyDisplay; font.pixelSize: Theme.fsLead; color: Theme.text
                        }
                    }
                }
            }
        }
    }
}
