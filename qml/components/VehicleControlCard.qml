import QtQuick
import ".."

// COVESA VSS Cockpit Panel (car button or voice command). Glance-capped when driving.
Item {
    id: root
    readonly property var panel: assistant.vehiclePanel || ({})
    readonly property var tires: panel.tirePsi || ({})
    readonly property bool driving: assistant.isDriving
    property int lastPreview: -1
    function preview() {
        if (!panel.open) dismiss.stop()
        else if (panel.preview && panel.previewId !== lastPreview) {
            lastPreview = panel.previewId
            dismiss.restart()
        } else if (!panel.preview) dismiss.stop()
    }
    Component.onCompleted: preview()
    onPanelChanged: if (dismiss) preview()
    Timer {
        id: dismiss
        interval: 2000
        onTriggered: if (root.panel.open && root.panel.preview && root.panel.previewId === root.lastPreview) {
            if (!root.driving) assistant.closeLocationMap()
            assistant.actionTriggered("vss_panel_toggle", {open: false, previewId: root.lastPreview})
        }
    }
    TapHandler { onPressedChanged: if (pressed) dismiss.stop() }

    Loader {
        anchors.fill: parent
        active: !root.driving
        sourceComponent: Component {
            VehicleDomains { panel: root.panel }
        }
    }

    Rectangle {
        visible: root.driving
        anchors.fill: parent
        color: Qt.rgba(0.02, 0.04, 0.09, 0.72)
        MouseArea { anchors.fill: parent; onClicked: assistant.toggleVehiclePanel() }
    }

    GlassPanel {
        visible: root.driving
        anchors.centerIn: parent
        width: Math.min(parent.width - 80, 1280)
        height: 320
        topTint: Qt.rgba(0.14, 0.20, 0.44, 0.90)
        bottomTint: Qt.rgba(0.06, 0.09, 0.22, 0.94)

        MouseArea { anchors.fill: parent } // absorb taps inside panel

        Item {
            anchors.fill: parent
            anchors.margins: 32

            Row {
                id: topRow
                width: parent.width; height: 54; spacing: 18
                Icon { name: "car"; size: 38; anchors.verticalCenter: parent.verticalCenter; color: Theme.action }
                Text {
                    anchors.verticalCenter: parent.verticalCenter
                    text: "Vehicle & COVESA VSS Controls"
                    font.family: Theme.familyDisplay; font.pixelSize: Theme.fsLead; font.weight: Font.DemiBold
                    color: Theme.text
                }
                Text {
                    visible: Boolean(root.panel.tempSplit)
                    anchors.verticalCenter: parent.verticalCenter
                    text: "Zone split > 3°C"
                    font.family: Theme.family; font.pixelSize: Theme.fsCaption
                    color: Theme.action
                }
                Item { width: 1; height: 1 }
            }

            PillButton {
                anchors.right: parent.right; anchors.top: parent.top
                height: 54; text: "Close"
                onClicked: assistant.toggleVehiclePanel()
            }

            Row {
                id: metricsRow
                anchors.top: topRow.bottom; anchors.topMargin: 28
                anchors.left: parent.left; anchors.right: parent.right
                spacing: 24

                GlassPanel {
                    width: 280; height: 150; radius: Theme.radiusInset
                    Column {
                        anchors.centerIn: parent; spacing: 8
                        Text { text: root.panel.fuelPct !== undefined ? "Fuel & Range" : "Battery & Range"; font.family: Theme.family; font.pixelSize: 18; color: Theme.textDim }
                        Text {
                            text: Math.round(root.panel.fuelPct ?? root.panel.batteryPct ?? 0) + "% · " + Math.round(root.panel.fuelRangeKm ?? root.panel.rangeKm ?? 0) + " km"
                            font.family: Theme.familyDisplay; font.pixelSize: 30; color: Theme.ok
                        }
                    }
                }
                GlassPanel {
                    width: 280; height: 150; radius: Theme.radiusInset
                    Column {
                        anchors.centerIn: parent; spacing: 8
                        Text { text: "Cabin Climate (C)"; font.family: Theme.family; font.pixelSize: 18; color: Theme.textDim }
                        Text {
                            text: "Drv " + (root.panel.driverTempC || 22) + "° · Pax " + (root.panel.passengerTempC || 22) + "°"
                            font.family: Theme.familyDisplay; font.pixelSize: 26; color: Theme.text
                        }
                    }
                }
                GlassPanel {
                    width: 300; height: 150; radius: Theme.radiusInset
                    Column {
                        anchors.centerIn: parent; spacing: 8
                        Text { text: "Tire Pressure (PSI)"; font.family: Theme.family; font.pixelSize: 18; color: Theme.textDim }
                        Text {
                            text: "FL " + (root.tires.fl || "—") + " · FR " + (root.tires.fr || "—")
                                  + "\nRL " + (root.tires.rl || "—") + " · RR " + (root.tires.rr || "—")
                            font.family: Theme.family; font.pixelSize: 20; color: Theme.text
                        }
                    }
                }
                GlassPanel {
                    width: 280; height: 150; radius: Theme.radiusInset
                    Column {
                        anchors.centerIn: parent; spacing: 8
                        Text { text: "Apertures & DTCs"; font.family: Theme.family; font.pixelSize: 18; color: Theme.textDim }
                        Text {
                            readonly property int dtcCount: (root.panel.dtcs || []).length
                            text: "Sunroof " + (root.panel.sunroofPct || 0) + "% · " + (dtcCount === 0 ? "0 DTCs" : dtcCount + " DTCs")
                            font.family: Theme.family; font.pixelSize: 22; color: dtcCount === 0 ? Theme.text : Theme.alert
                        }
                    }
                }
            }

        }
    }
}
