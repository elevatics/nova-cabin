import QtQuick
import ".."

// Driver sheet: a side menu and one page. Opened from the status-bar avatar.
GlassPanel {
    id: root
    property var driver: ({ open: false, tab: "profile", state: ({}) })
    readonly property var sheetState: (root.driver && root.driver.state) || ({})
    readonly property var pending: root.sheetState.pending || null
    readonly property string notice: root.sheetState.notice || ""
    readonly property var menuTop: [
        { "id": "face", "label": "Face ID", "icon": "user", "indent": true },
        { "id": "voice", "label": "Voice ID", "icon": "mic", "indent": true }
    ]
    readonly property var menuRest: [
        { "id": "models", "label": "Models", "icon": "sparkle", "indent": false },
        { "id": "cards", "label": "Cards", "icon": "card", "indent": false },
        { "id": "memory", "label": "Memory", "icon": "clock", "indent": false },
        { "id": "profile", "label": "Profile", "icon": "user", "indent": false },
        { "id": "apps", "label": "Apps", "icon": "grid", "indent": false }
    ]
    signal closed()
    radius: Theme.radiusCard
    topTint: "#111b40"
    bottomTint: "#0a1230"
    borderColor: Theme.hairlineHi

    function showTab(tab) {
        assistant.actionTriggered("driver_tab", ({ "tab": tab }))
    }

    function primaryPerson() {
        var items = (root.sheetState.profile && root.sheetState.profile.items) || []
        var i
        for (i = 0; i < items.length; i++)
            if (items[i].role === "driver")
                return items[i]
        return items.length ? items[0] : ({})
    }

    MouseArea { anchors.fill: parent }

    Column {
        anchors.fill: parent
        anchors.margins: 28
        spacing: 14

        Row {
            width: parent.width
            height: 72
            spacing: 16
            Rectangle {
                objectName: "driverAvatar"
                width: 64
                height: 64
                radius: 32
                color: "transparent"
                border.width: 1.5
                border.color: Qt.rgba(0.85, 0.9, 1, 0.55)
                anchors.verticalCenter: parent.verticalCenter
                RoundedImage {
                    anchors.fill: parent
                    anchors.margins: 3
                    radius: width / 2
                    source: Theme.asset("driver.png")
                }
            }
            Text {
                id: driverName
                objectName: "driverName"
                text: {
                    var person = root.primaryPerson()
                    return (person && person.name) ? person.name : "Driver"
                }
                textFormat: Text.PlainText
                color: Theme.text
                font.family: Theme.familyDisplay
                font.pixelSize: 32
                font.weight: Font.Medium
                anchors.verticalCenter: parent.verticalCenter
            }
            Item { width: Math.max(0, parent.width - 64 - driverName.implicitWidth - 64 - 48); height: 1 }
            Rectangle {
                id: closeBtn
                objectName: "closeSheet"
                width: 64
                height: 64
                radius: 32
                color: Qt.rgba(1, 1, 1, 0.08)
                anchors.verticalCenter: parent.verticalCenter
                Icon {
                    anchors.centerIn: parent
                    name: "close"
                    size: 28
                    color: Theme.textDim
                }
                MouseArea {
                    anchors.fill: parent
                    onClicked: {
                        assistant.actionTriggered("driver_close", ({}))
                        root.closed()
                    }
                }
            }
        }

        Rectangle {
            objectName: "sheetDivider"
            width: parent.width
            height: 1
            color: Theme.hairline
        }

        Text {
            width: parent.width
            visible: root.notice !== ""
            text: root.notice
            textFormat: Text.PlainText
            wrapMode: Text.WordWrap
            color: Theme.alert
            font.family: Theme.family
            font.pixelSize: Theme.fsCaption + 2
        }

        Row {
            id: body
            width: parent.width
            height: parent.height - y
            spacing: 20

            Column {
                id: menu
                width: 280
                height: parent.height
                spacing: 6

                Text {
                    objectName: "biometricsHeader"
                    width: parent.width
                    text: "Biometrics"
                    textFormat: Text.PlainText
                    color: Theme.textFaint
                    font.family: Theme.family
                    font.pixelSize: Theme.fsCaption
                    font.capitalization: Font.AllUppercase
                    topPadding: 8
                    bottomPadding: 4
                }
                Repeater {
                    model: root.menuTop
                    delegate: menuButton
                }
                Item { width: 1; height: 10 }
                Repeater {
                    model: root.menuRest
                    delegate: menuButton
                }
            }

            Rectangle {
                width: 1
                height: parent.height
                color: Theme.hairline
            }

            Item {
                width: parent.width - menu.width - body.spacing - 1
                height: parent.height
                ProfileSheet {
                    anchors.fill: parent
                    visible: root.driver.tab === "profile"
                    profile: root.sheetState.profile || ({})
                }
                EnrollVoice {
                    anchors.fill: parent
                    visible: root.driver.tab === "voice"
                    voice: root.sheetState.voice || ({})
                    consent: !!(root.sheetState.consent && root.sheetState.consent.voice)
                }
                EnrollFace {
                    anchors.fill: parent
                    visible: root.driver.tab === "face"
                    face: root.sheetState.face || ({})
                    consent: !!(root.sheetState.consent && root.sheetState.consent.face)
                }
                CardsSheet {
                    anchors.fill: parent
                    visible: root.driver.tab === "cards"
                    cards: root.sheetState.cards || []
                }
                MemorySheet {
                    anchors.fill: parent
                    visible: root.driver.tab === "memory"
                    memory: root.sheetState.memory || ({})
                }
                ModelsSheet {
                    anchors.fill: parent
                    visible: root.driver.tab === "models"
                    models: root.sheetState.models || ({})
                    connections: root.sheetState.connections || ({})
                }
                AppsSheet {
                    anchors.fill: parent
                    visible: root.driver.tab === "apps"
                    profileId: {
                        var person = root.primaryPerson()
                        return (person && person.id) ? person.id : ""
                    }
                    email: {
                        var person = root.primaryPerson()
                        var google = (person && person.google) || ({})
                        return google.email || ""
                    }
                    busy: {
                        var person = root.primaryPerson()
                        var google = (person && person.google) || ({})
                        return google.busy === true
                    }
                    errorText: {
                        var person = root.primaryPerson()
                        var google = (person && person.google) || ({})
                        return google.error || ""
                    }
                    services: {
                        var person = root.primaryPerson()
                        var google = (person && person.google) || ({})
                        return google.services || ({})
                    }
                    qrUrl: {
                        var person = root.primaryPerson()
                        var google = (person && person.google) || ({})
                        return google.qr_url || ""
                    }
                    qrImage: {
                        var person = root.primaryPerson()
                        var google = (person && person.google) || ({})
                        return google.qr_image || ""
                    }
                }
            }
        }
    }

    Component {
        id: menuButton
        Rectangle {
            required property var modelData
            objectName: "tab_" + modelData.id
            width: menu.width - (modelData.indent ? 24 : 0)
            x: modelData.indent ? 24 : 0
            height: 64
            radius: 18
            color: root.driver.tab === modelData.id ? Theme.action : "transparent"
            Row {
                anchors.left: parent.left
                anchors.leftMargin: 16
                anchors.verticalCenter: parent.verticalCenter
                spacing: 12
                Icon {
                    visible: modelData.id !== "face"
                    name: modelData.icon || "grid"
                    size: 26
                    color: root.driver.tab === modelData.id ? "#1A1206" : Theme.iconInk
                    anchors.verticalCenter: parent.verticalCenter
                }
                FaceGlyph {
                    visible: modelData.id === "face"
                    size: 26
                    color: root.driver.tab === modelData.id ? "#1A1206" : Theme.iconInk
                    anchors.verticalCenter: parent.verticalCenter
                }
                Text {
                    text: modelData.label
                    textFormat: Text.PlainText
                    color: root.driver.tab === modelData.id ? "#1A1206" : Theme.text
                    font.family: Theme.family
                    font.pixelSize: 22
                    anchors.verticalCenter: parent.verticalCenter
                }
            }
            MouseArea {
                objectName: "tab_" + modelData.id + "_hit"
                anchors.fill: parent
                onClicked: root.showTab(modelData.id)
            }
        }
    }

    Rectangle {
        anchors.fill: parent
        radius: root.radius
        color: Qt.rgba(0.02, 0.03, 0.08, 0.86)
        visible: root.pending !== null
        z: 10
        MouseArea { anchors.fill: parent }
        Rectangle {
            id: dialog
            width: Math.min(parent.width - 120, 880)
            height: dialogCol.implicitHeight + 64
            anchors.centerIn: parent
            radius: Theme.radiusCard
            color: "#101a3e"
            border.width: 1.5
            border.color: Theme.hairlineHi
            Column {
                id: dialogCol
                x: 32; y: 32
                width: parent.width - 64
                spacing: 28
                Text {
                    width: parent.width
                    wrapMode: Text.WordWrap
                    text: root.pending ? (root.pending.text || "Are you sure?") : ""
                    textFormat: Text.PlainText
                    color: Theme.text
                    font.family: Theme.family
                    font.pixelSize: Theme.fsLead
                }
                Row {
                    spacing: 16
                    PillButton { text: "Cancel"; onClicked: assistant.actionTriggered("driver_cancel", ({})) }
                    PillButton { text: "Confirm"; primary: true; onClicked: assistant.actionTriggered("driver_confirm", ({})) }
                }
            }
        }
    }
}
