pragma ComponentBehavior: Bound
import QtQuick
import ".."

GlassPanel {
    id: root
    required property var panel
    readonly property var domains: panel.domains || []
    readonly property var icons: ["Brake", "CarInfo1", "Display", "Door", "DrivingMode", "EvBattery",
        "Fuel", "Hvac", "Light", "Odometer", "Safety", "Seat", "SideMirror", "Steeringwheel",
        "Tire", "Toll", "TurnSignal", "Window", "Wiper"]
    function displayName(name) { return name === "EV Battery" ? "Battery level" : name }
    property int selected: 7
    property int lastFocus: -1
    function focusControl() {
        if (!panel.focusDomain || panel.previewId === lastFocus) return
        if (panel.previewId !== undefined) lastFocus = panel.previewId
        const index = panel.domains.findIndex(d => d.name === panel.focusDomain)
        if (index >= 0) {
            search.clear()
            selected = index
            grid.contentY = 0
            const row = !panel.focusAction ? 0 : panel.domains[index].features.findIndex(f => f.action === panel.focusAction)
            if (row >= 0) Qt.callLater(function() {
                if (grid && selected === index && !query) grid.positionViewAtIndex(row, GridView.Contain)
            })
        }
    }
    Component.onCompleted: focusControl()
    onPanelChanged: if (grid && search) focusControl()
    readonly property string query: search.text.trim().toLowerCase()
    readonly property var domain: domains[selected] || {name: "", features: []}
    readonly property int total: domains.reduce((n, d) => n + d.features.length, 0)
    readonly property var results: {
        if (!query) return domain.features
        let hits = []
        for (const d of domains)
            for (const f of d.features)
                if ((d.name + " " + displayName(d.name) + " " + f.name).toLowerCase().includes(query))
                    hits.push(f)
        return hits
    }
    topTint: "#17234b"
    bottomTint: "#0b1230"
    radius: 32
    MouseArea { anchors.fill: parent }
    component Caption: Text {
        font.family: Theme.family
        font.pixelSize: 20
        color: Theme.textDim
        verticalAlignment: Text.AlignVCenter
        textFormat: Text.PlainText
    }
    Row {
        x: 37; y: 31; spacing: 18
        Image { width: 38; height: 38; y: 8; source: "vehicle/IconCarInfo.svg" }
        Caption { text: "Vehicle Controls"; height: 54; font.pixelSize: 30; font.weight: Font.DemiBold; color: Theme.text }
        Caption { text: root.domains.length + " domains · " + root.total + " features" + (root.panel.simulated ? "" : " · VSS"); height: 54 }
        Rectangle {
            width: 380; height: 54; radius: 27
            color: "#80050913"; border.color: search.activeFocus ? Theme.action : Theme.hairline
            TextInput {
                id: search
                objectName: "vehicleSearch"
                anchors.fill: parent; anchors.leftMargin: 21; anchors.rightMargin: 21
                verticalAlignment: TextInput.AlignVCenter
                clip: true; color: Theme.text; font.family: Theme.family; font.pixelSize: 20
                maximumLength: 80
                Keys.onEscapePressed: clear()
                onTextChanged: grid.contentY = 0
                Caption { anchors.fill: parent; text: "Search features…"; visible: !search.text && !search.activeFocus }
            }
        }
        PillButton { text: "Close"; height: 54; onClicked: assistant.toggleVehiclePanel() }
        Caption {
            height: 54; width: Math.min(implicitWidth, 320)
            elide: Text.ElideRight; color: Theme.ok; visible: !!text
            text: root.panel.activity || ""
        }
        Caption { height: 54; visible: Boolean(root.panel.tempSplit); color: Theme.action; text: "Zone split > 3°C" }
    }
    Caption { x: 37; y: 109; font.pixelSize: 16; text: "VEHICLE DOMAINS" }
    Grid {
        x: 37; y: 142; columns: 5; spacing: 12
        Repeater {
            model: root.domains.length
            Rectangle {
                id: tile
                required property int index
                readonly property var domain: root.domains[index]
                readonly property bool selected: !root.query && root.selected === index
                objectName: "vehicleDomain" + index
                width: 112; height: 112; radius: 20
                color: selected ? "#29ffb25e" : Theme.glassInset
                border.color: selected || activeFocus ? Theme.action : Theme.hairline
                activeFocusOnTab: true
                Accessible.role: Accessible.Button
                Accessible.name: root.displayName(domain.name)
                Accessible.onPressAction: selectDomain()
                function selectDomain() {
                    root.selected = index
                    search.clear()
                    grid.contentY = 0
                    forceActiveFocus()
                }
                Keys.onReturnPressed: selectDomain()
                Keys.onSpacePressed: selectDomain()
                TapHandler { onTapped: tile.selectDomain() }
                Image { anchors.horizontalCenter: parent.horizontalCenter; y: 14; width: 34; height: 34
                    source: "vehicle/Icon" + root.icons[tile.index] + ".svg" }
                Caption { anchors.horizontalCenter: parent.horizontalCenter; y: 54; font.pixelSize: 17
                    color: tile.selected ? Theme.text : Theme.textDim; text: root.displayName(tile.domain.name) }
                Caption { anchors.horizontalCenter: parent.horizontalCenter; y: 81; font.pixelSize: 14
                    text: tile.domain.features.length }
            }
        }
    }
    Row {
        x: 677; y: 109; spacing: 14
        Image {
            visible: !root.query && !!root.domain.name
            width: 30; height: 30
            source: visible ? "vehicle/Icon" + (root.selected === 7 ? "Hvac1" : root.icons[root.selected]) + ".svg" : ""
        }
        Caption { text: root.query ? "Search results" : root.displayName(root.domain.name); color: Theme.text
            font.pixelSize: 26; font.weight: Font.DemiBold }
        Caption { height: 31; font.pixelSize: 18; text: root.results.length + " features"
            + (!root.query && root.domain.name === "Door" ? (root.panel.doorParked ? " · Parked" : " · Confirmed stop required")
               : !root.query && ["Seat", "Side Mirror", "Drive Mode"].indexOf(root.domain.name) >= 0
                 ? (root.panel.parked ? " · Parked" : " · Park unconfirmed") : "") }
    }
    GridView {
        id: grid
        objectName: "vehicleFeatures"
        x: 677; y: 154; width: 1080; height: parent.height - y - 24
        clip: true; cellWidth: 360; cellHeight: 196
        model: root.results
        boundsBehavior: Flickable.StopAtBounds
        delegate: VehicleFeature {
            required property var modelData
            feature: modelData
            border.color: root.panel.focusAction === modelData.action ? Theme.action : "#2e8ca6ff"
            width: 344; height: 180
            onEdited: value => {
                if (!assistant.isDriving && feature.action)
                    assistant.vssAction(feature.action, {value: value})
            }
        }
        Caption { visible: !grid.count; text: root.query ? "No matching features" : "Waiting for vehicle signals…" }
    }
}
