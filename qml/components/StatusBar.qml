import QtQuick
import ".."

Item {
    id: root
    property string driverName: "Driver"
    property url driverPhoto: Theme.asset("driver.png")
    property string clock: Qt.formatTime(new Date(), "h:mm AP")
    property string outsideTemp: "72°F"
    property bool simulation: false
    property var tour: ({})
    property string network: "5G"
    property int signalBars: 4
    property bool bluetooth: true
    property bool wifi: true
    property string gpsState: ""
    property bool gpsEnabled: true
    property var notice: ({})
    property string noticeCode: ""
    property var presence: ({})
    property var ollamaStatus: ({})
    property bool noticeOpen: false
    readonly property string ollamaState: String((ollamaStatus && ollamaStatus.state) || "")
    readonly property int ollamaReady: Number((ollamaStatus && ollamaStatus.ready) || 0)
    readonly property int ollamaTotal: Number((ollamaStatus && ollamaStatus.total) || 0)
    readonly property bool ollamaVisible: ollamaTotal > 0 && (ollamaState === "warming" || ollamaState === "ready" || ollamaState === "degraded")
    readonly property bool presenceOn: {
        var p = root.presence || {}
        var state = String(p.state || "")
        return state !== "" || p.camera === true || p.camera === false
    }
    readonly property bool cameraOff: {
        var p = root.presence || {}
        return p.camera_on === undefined ? p.camera === false : p.camera_on === false
    }
    readonly property color presenceColor: {
        var p = root.presence || {}
        if (p.state === "spoof")
            return Theme.alert
        if (root.cameraOff)
            return Theme.textFaint
        return Theme.action
    }
    readonly property real presenceOpacity: {
        var p = root.presence || {}
        return (p.state !== "spoof" && root.cameraOff) ? 0.45 : 1.0
    }
    readonly property bool hasNotice: noticeCode !== ""
    onHasNoticeChanged: noticeOpen = hasNotice
    height: Theme.statusH

    Timer { interval: 1000; running: true; repeat: true; triggeredOnStart: true
            onTriggered: root.clock = Qt.formatTime(new Date(), "h:mm AP") }

    // profile
    Row {
        x: 48; anchors.verticalCenter: parent.verticalCenter; spacing: 18
        Item {
            width: 52; height: 52
            Rectangle { anchors.fill: parent; radius: width / 2; color: "transparent"
                        border.width: 1.5; border.color: Qt.rgba(0.85, 0.9, 1, 0.55) }
            RoundedImage { anchors.fill: parent; anchors.margins: 3; radius: width / 2; source: root.driverPhoto }
            MouseArea { anchors.fill: parent; onClicked: assistant.actionTriggered("driver_open", ({})) }
        }
        Text { text: root.driverName; color: Theme.text; font.family: Theme.family
               font.pixelSize: Theme.fsStatus; anchors.verticalCenter: parent.verticalCenter }
        Item {
            id: presenceChip
            objectName: "presenceChip"
            visible: root.presenceOn
            width: 60
            height: 60
            anchors.verticalCenter: parent.verticalCenter
            Rectangle {
                width: 52
                height: 36
                radius: 18
                anchors.centerIn: parent
                color: Qt.rgba(0.55, 0.62, 0.78, 0.16)
                border.width: 1
                border.color: Theme.hairline
                Icon {
                    objectName: "presenceCamIcon"
                    anchors.centerIn: parent
                    name: "camera"
                    size: 20
                    color: root.presenceColor
                    opacity: root.presenceOpacity
                }
                Rectangle {
                    visible: root.cameraOff && root.presence.state !== "spoof"
                    width: 26
                    height: 2
                    radius: 1
                    anchors.centerIn: parent
                    rotation: -45
                    color: Theme.textFaint
                }
            }
            MouseArea {
                objectName: "presenceCamToggle"
                anchors.fill: parent
                function press() { assistant.actionTriggered("camera_toggle", ({})) }
                onClicked: press()
            }
        }
        Rectangle {          // simulation badge (+ tour progress)
            visible: root.simulation
            anchors.verticalCenter: parent.verticalCenter
            height: 34; radius: 17; width: simRow.implicitWidth + 30
            color: Qt.rgba(1.0, 0.70, 0.40, 0.12); border.width: 1; border.color: Qt.rgba(1.0, 0.74, 0.45, 0.55)
            Row {
                id: simRow; anchors.centerIn: parent; spacing: 10
                Rectangle { width: 8; height: 8; radius: 4; color: Theme.action; anchors.verticalCenter: parent.verticalCenter
                            SequentialAnimation on opacity { running: !!root.tour.running; loops: Animation.Infinite
                                NumberAnimation { to: 0.25; duration: 700 } NumberAnimation { to: 1; duration: 700 } } }
                Text {
                    text: "SIMULATION" + (root.tour.running ? "  ·  TOUR " + root.tour.step + "/" + root.tour.total : "")
                    color: "#FFD3A3"; font.family: Theme.family; font.pixelSize: 16; font.weight: Font.Medium
                    font.letterSpacing: 1.2
                }
            }
        }
        Rectangle {          // local Ollama warming / ready indicator
            id: ollamaPill
            objectName: "ollamaWarmingPill"
            visible: root.ollamaVisible && !root.simulation
            anchors.verticalCenter: parent.verticalCenter
            height: 32; radius: 16; width: ollamaRow.implicitWidth + 24
            color: root.ollamaState === "ready"
                   ? Qt.rgba(0.32, 0.85, 0.58, 0.12)
                   : Qt.rgba(1.0, 0.72, 0.36, 0.12)
            border.width: 1
            border.color: root.ollamaState === "ready"
                          ? Qt.rgba(0.32, 0.85, 0.58, 0.45)
                          : Qt.rgba(1.0, 0.74, 0.42, 0.50)
            Row {
                id: ollamaRow; anchors.centerIn: parent; spacing: 8
                Rectangle {
                    width: 8; height: 8; radius: 4; anchors.verticalCenter: parent.verticalCenter
                    color: root.ollamaState === "ready" ? Theme.ok : Theme.action
                    SequentialAnimation on opacity {
                        running: root.ollamaState === "warming"; loops: Animation.Infinite
                        NumberAnimation { to: 0.25; duration: 650 }
                        NumberAnimation { to: 1.0; duration: 650 }
                    }
                }
                Text {
                    objectName: "ollamaWarmingText"
                    text: root.ollamaState === "warming"
                          ? ("Warming models " + root.ollamaReady + "/" + root.ollamaTotal)
                          : (root.ollamaState === "ready"
                             ? "Models ready"
                             : ("Models partial " + root.ollamaReady + "/" + root.ollamaTotal))
                    color: root.ollamaState === "ready" ? "#B8F5D4" : "#FFE0B2"
                    font.family: Theme.family; font.pixelSize: 14; font.weight: Font.Medium
                    anchors.verticalCenter: parent.verticalCenter
                }
            }
        }
    }

    Text {
        anchors.centerIn: parent
        text: root.clock; color: Theme.text
        font.family: Theme.family; font.pixelSize: 30; font.weight: Font.Medium
        font.features: { "tnum": 1 }
    }

    Row {
        anchors.right: parent.right; anchors.rightMargin: 44
        anchors.verticalCenter: parent.verticalCenter
        spacing: 34
        Text { visible: root.outsideTemp !== ""; text: root.outsideTemp; color: Theme.text; font.family: Theme.family
               font.pixelSize: Theme.fsStatus; anchors.verticalCenter: parent.verticalCenter }
        Item { width: 4; height: 1 }
        Item {   // cellular bars with dimmed inactive bars
            width: 34; height: 30; anchors.verticalCenter: parent.verticalCenter
            Repeater {
                model: 4
                Rectangle {
                    width: 5; radius: 1.5
                    height: 9 + index * 6
                    x: index * 8; y: parent.height - height - 2
                    color: index < root.signalBars ? Theme.text : Qt.rgba(1, 1, 1, 0.22)
                }
            }
        }
        Text { text: root.network; color: Theme.text; font.family: Theme.family; font.weight: Font.Medium
               font.pixelSize: 25; anchors.verticalCenter: parent.verticalCenter }
        Icon { name: "bluetooth"; size: 30; anchors.verticalCenter: parent.verticalCenter
               opacity: root.bluetooth ? 1 : 0.3 }
        Icon { name: "wifi"; size: 32; anchors.verticalCenter: parent.verticalCenter
               opacity: root.wifi ? 1 : 0.3 }
        Item {
            id: locator
            width: 44; height: 44; anchors.verticalCenter: parent.verticalCenter
            readonly property bool live: root.gpsEnabled && root.gpsState === "fix"
            readonly property bool searching: root.gpsEnabled && root.gpsState === "no_fix"
            Icon { id: locIcon; name: "pin"; size: 32; anchors.centerIn: parent
                   color: locator.live ? Theme.action : Theme.iconInk
                   opacity: locator.live ? 1 : (locator.searching ? 0.85 : 0.35)
                   SequentialAnimation on opacity {
                       running: locator.searching; loops: Animation.Infinite
                       NumberAnimation { to: 0.3; duration: 800; easing.type: Easing.InOutSine }
                       NumberAnimation { to: 1; duration: 800; easing.type: Easing.InOutSine } } }
            Rectangle { visible: !root.gpsEnabled; width: 36; height: 2.5; radius: 1.25
                        anchors.centerIn: parent; rotation: -45; color: Theme.iconInk; opacity: 0.55 }
            MouseArea { anchors.fill: parent; anchors.margins: -8
                        onClicked: assistant.actionTriggered("gps_toggle", ({})) }
        }
        Item {
            id: bell
            width: 44; height: 44; anchors.verticalCenter: parent.verticalCenter
            Icon { name: "bell"; size: 32; anchors.centerIn: parent }
            Rectangle { visible: root.hasNotice; width: 9; height: 9; radius: 4.5
                        color: Theme.action; x: 28; y: 6
                        border.width: 2; border.color: Theme.bgTop }
            MouseArea {
                anchors.fill: parent
                enabled: root.hasNotice
                onClicked: root.noticeOpen = !root.noticeOpen
            }
        }
    }

    Rectangle {
        visible: root.noticeOpen && root.hasNotice
        z: 60
        width: 360; height: 118; radius: 22
        anchors.right: parent.right; anchors.rightMargin: 36
        anchors.top: parent.bottom; anchors.topMargin: 8
        color: "#1c2028"
        border.width: 1; border.color: Qt.rgba(1, 1, 1, 0.16)
        Rectangle {
            x: 16; y: 18; width: 34; height: 34; radius: 10
            color: Theme.action
            Icon { anchors.centerIn: parent; name: "bell"; size: 18; color: "#14182A" }
        }
        Column {
            x: 64; y: 16; width: parent.width - 80; spacing: 4
            Text { text: "YOUR PHONE"; color: Theme.textDim; font.family: Theme.family
                   font.pixelSize: 12; font.weight: Font.DemiBold; font.letterSpacing: 1.1 }
            Text { text: root.noticeCode; color: Theme.text; font.family: Theme.family
                   font.pixelSize: 28; font.weight: Font.Bold; font.letterSpacing: 3 }
            Text { width: parent.width; elide: Text.ElideRight
                   text: root.notice.purpose ? ("To approve " + root.notice.purpose) : "Checkout code"
                   color: Theme.textDim; font.family: Theme.family; font.pixelSize: 14 }
        }
    }

    // luminous base line
    Rectangle {
        anchors.bottom: parent.bottom; width: parent.width; height: 1
        gradient: Gradient {
            orientation: Gradient.Horizontal
            GradientStop { position: 0.0; color: "transparent" }
            GradientStop { position: 0.18; color: Qt.rgba(0.40, 0.55, 1.0, 0.55) }
            GradientStop { position: 0.5; color: Qt.rgba(0.40, 0.55, 1.0, 0.18) }
            GradientStop { position: 0.85; color: Qt.rgba(0.40, 0.55, 1.0, 0.08) }
            GradientStop { position: 1.0; color: "transparent" }
        }
    }
}
