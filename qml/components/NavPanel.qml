import QtQuick
import ".."

// Navigation view: large route map with a trip strip. Replaces the
// conversation column while active; the avatar stays.
GlassPanel {
    id: root
    function direction(value) {
        const v = String(value || "").toLowerCase()
        if (v.indexOf("uturn") >= 0 || v.indexOf("u-turn") >= 0) return 180
        const angle = v.indexOf("slight") >= 0 ? 45 : v.indexOf("sharp") >= 0 ? 135 : 90
        if (/\bright\b/.test(v)) return angle
        if (/\bleft\b/.test(v)) return -angle
        return 0
    }
    function laneLabel(lane) {
        if (!lane) return ""
        if (lane.label) return lane.label
        const signs = lane.active_indication ? [lane.active_indication] : (lane.indications || [])
        return signs.map(function(sign) {
            return ({"0":"↑", "45":"↗", "-45":"↖", "90":"→", "-90":"←",
                     "135":"↘", "-135":"↙", "180":"↶"})[String(direction(sign))]
        }).join("")
    }
    property var nav: ({})
    signal closed()
    height: 760

    RoundedImage {
        id: map
        x: 20; y: 20; width: parent.width - 40; height: parent.height - 156
        radius: Theme.radiusInset
        source: root.nav.map || ""
        overlayBottom: 0.35
        Rectangle { anchors.fill: parent; radius: Theme.radiusInset; color: "transparent"
                    border.width: 1; border.color: Qt.rgba(1, 1, 1, 0.12) }
        MapSurface { anchors.fill: parent; visible: assistant.mapLive }

        // next manoeuvre chip + lane guidance + waypoints
        Column {
            x: 22; y: 22; spacing: 10
            width: map.width - 190

            Rectangle {
                visible: !!(root.nav.next_maneuver || root.nav.name) && root.nav.name !== "Current location" && root.nav.active !== false
                height: 84; radius: 22
                width: Math.min(Math.max(dest.implicitWidth, sub.implicitWidth) + 130, map.width - 200)
                color: Qt.rgba(0.04, 0.06, 0.16, 0.84); border.width: 1; border.color: Theme.hairlineHi
                Rectangle { x: 14; anchors.verticalCenter: parent.verticalCenter; width: 56; height: 56; radius: 16
                            color: Theme.action
                            Icon { anchors.centerIn: parent; name: "arrow_up"; rotation: root.direction(root.nav.modifier || root.nav.next_maneuver); size: 34; stroke: 2.2; color: "#1A1206" } }
                Column {
                    x: 88; anchors.verticalCenter: parent.verticalCenter; spacing: 2
                    Text { id: sub
                           text: (root.nav.turn_distance ? root.nav.turn_distance + "  ·  " : "")
                                 + (root.nav.road_name || (root.nav.next_maneuver ? "To " + (root.nav.name || "") : "Heading to"))
                           color: Theme.textDim; elide: Text.ElideRight
                           width: Math.min(implicitWidth, map.width - 330)
                           font.family: Theme.family; font.pixelSize: 17 }
                    Text { id: dest
                           text: root.nav.next_maneuver || root.nav.name || ""
                           color: Theme.text; elide: Text.ElideRight
                           width: Math.min(implicitWidth, map.width - 330)
                           font.family: Theme.family; font.pixelSize: 25; font.weight: Font.Medium }
                }
            }

            // Lane guidance pills (populated by NavAgent / Mapbox intersections)
            Row {
                visible: !!(root.nav.lanes && root.nav.lanes.length > 0) && root.nav.active !== false
                spacing: 6
                Repeater {
                    model: root.nav.lanes || []
                    Rectangle {
                        height: 38; width: Math.max(44, children[0].implicitWidth + 14); radius: 10
                        color: (modelData && modelData.active) ? Qt.rgba(0.30, 0.54, 1.0, 0.88) : Qt.rgba(0.06, 0.09, 0.18, 0.78)
                        border.width: 1
                        border.color: (modelData && modelData.active) ? "#9BC2FF" : Theme.hairline
                        Text {
                            anchors.centerIn: parent
                            text: root.laneLabel(modelData)
                            color: Theme.text
                            font.family: Theme.family; font.pixelSize: 16; font.weight: Font.DemiBold
                        }
                    }
                }
            }

            // Multi-stop waypoint chips
            Row {
                visible: !!(root.nav.waypoints && root.nav.waypoints.length > 1) && root.nav.active !== false
                spacing: 8
                Repeater {
                    model: root.nav.waypoints || []
                    Rectangle {
                        height: 28; width: Math.min(wpTxt.implicitWidth + 24, 180); radius: 14
                        color: Qt.rgba(0.06, 0.09, 0.18, 0.80); border.width: 1; border.color: Theme.hairline
                        Text {
                            id: wpTxt; anchors.centerIn: parent
                            text: (index + 1) + ". " + String(modelData || "")
                            elide: Text.ElideRight; width: parent.width - 18
                            color: Theme.text; font.family: Theme.family; font.pixelSize: 14
                        }
                    }
                }
            }
        }

        // Right-edge camera & map controls: Overview (5s), North Compass, Zoom +/-
        Column {
            anchors.right: parent.right; anchors.rightMargin: 22
            anchors.top: parent.top; anchors.topMargin: 22
            spacing: 12
            z: 2

            PillButton {
                visible: !!root.nav.name && root.nav.name !== "Current location" && root.nav.active !== false
                width: 148
                anchors.right: parent.right
                text: root.nav.camera_mode === "overview" ? "Puck View" : "Overview"
                icon: "route"
                onClicked: assistant.actionTriggered("nav_overview", ({ "hold_s": 5.0 }))
            }

            // North compass calibration button
            Rectangle {
                id: compassBtn
                width: 56; height: 56; radius: 18
                anchors.right: parent.right
                color: Qt.rgba(0.05, 0.08, 0.18, 0.86)
                border.width: 1.2
                border.color: root.nav.north_up ? Qt.rgba(1.0, 0.74, 0.45, 0.85) : Theme.hairlineHi
                scale: compassMa.pressed ? 0.94 : 1.0
                Behavior on scale { NumberAnimation { duration: Theme.durFast; easing.type: Easing.OutQuad } }

                Column {
                    anchors.centerIn: parent
                    spacing: 1
                    Text {
                        anchors.horizontalCenter: parent.horizontalCenter
                        text: "N"
                        color: "#FF6B5B"
                        font.family: Theme.family; font.pixelSize: 13; font.weight: Font.Bold
                    }
                    Icon {
                        anchors.horizontalCenter: parent.horizontalCenter
                        name: "compass"; size: 22; stroke: 1.8
                        color: root.nav.north_up ? "#FFE2C2" : Theme.iconInk
                    }
                }
                MouseArea {
                    id: compassMa
                    anchors.fill: parent
                    onClicked: assistant.actionTriggered("nav_compass_north", ({}))
                }
            }

            // Stacked + / - Zoom controls
            Rectangle {
                width: 56; height: 114; radius: 18
                anchors.right: parent.right
                color: Qt.rgba(0.05, 0.08, 0.18, 0.86)
                border.width: 1.2; border.color: Theme.hairlineHi

                Column {
                    anchors.fill: parent
                    Item {
                        width: 56; height: 56
                        Rectangle {
                            anchors.fill: parent; radius: 18
                            color: "white"; opacity: zoomInMa.pressed ? 0.14 : 0
                        }
                        Icon { anchors.centerIn: parent; name: "plus"; size: 24; stroke: 2.0; color: Theme.text }
                        MouseArea {
                            id: zoomInMa
                            anchors.fill: parent
                            onClicked: assistant.actionTriggered("nav_zoom", ({ "delta": 1.0 }))
                        }
                    }
                    Rectangle {
                        width: 34; height: 1; anchors.horizontalCenter: parent.horizontalCenter
                        color: Theme.hairline
                    }
                    Item {
                        width: 56; height: 57
                        Rectangle {
                            anchors.fill: parent; radius: 18
                            color: "white"; opacity: zoomOutMa.pressed ? 0.14 : 0
                        }
                        Icon { anchors.centerIn: parent; name: "minus"; size: 24; stroke: 2.0; color: Theme.text }
                        MouseArea {
                            id: zoomOutMa
                            anchors.fill: parent
                            onClicked: assistant.actionTriggered("nav_zoom", ({ "delta": -1.0 }))
                        }
                    }
                }
            }
        }
    }

    Row {
        x: 44; anchors.bottom: parent.bottom; anchors.bottomMargin: 34
        spacing: 56
        Repeater {
            model: [ { k: "Arrive", v: root.nav.eta || "—" },
                     { k: "Time",   v: root.nav.duration || "—" },
                     { k: "Distance", v: root.nav.distance || "—" },
                     { k: root.nav.gasoline ? "Fuel at arrival" : "Battery at arrival", v: root.nav.arrival || "—" } ]
            Column {
                spacing: 2
                Text { text: modelData.k; color: Theme.textDim; font.family: Theme.family; font.pixelSize: 18 }
                Text { text: modelData.v; color: index === 0 ? "#FFD3A3" : Theme.text
                       font.family: Theme.familyDisplay; font.pixelSize: 34; font.features: { "tnum": 1 } }
            }
        }
    }
    PillButton {
        anchors.right: parent.right; anchors.rightMargin: 28
        anchors.bottom: parent.bottom; anchors.bottomMargin: 34
        width: 200
        text: "End Route"; icon: "close"
        onClicked: root.closed()
    }
}
