import QtQuick
import QtQuick.Controls
import ".."

// Google apps, in the Connect Apps layout. Turning an app off is a second tap, not a face or phone check.
Item {
    id: root
    property string profileId: ""
    property string email: ""
    property bool busy: false
    property string errorText: ""
    property var services: ({})
    property string confirming: ""
    property string query: ""
    property bool managing: false
    property string detail: ""
    property bool disconnecting: false
    property string qrUrl: ""
    property string qrImage: ""
    property var shown: []
    property var installed: []

    readonly property int cols: width >= 900 ? 2 : 1
    readonly property real cellW: cols === 2 ? (width - 16) / 2 : width

    readonly property var catalog: [
        { "id": "gmail", "name": "Gmail", "icon": "gmail", "line": "Unread mail from the last day" },
        { "id": "drive", "name": "Drive", "icon": "drive", "line": "Files you ask Nova to save" },
        { "id": "calendar", "name": "Calendar", "icon": "calendar", "line": "Today's events" },
        { "id": "tasks", "name": "Tasks", "icon": "tasks", "line": "Due and overdue tasks" },
        { "id": "contacts", "name": "Contacts", "icon": "contacts", "line": "Names and addresses for drafts" },
        { "id": "slides", "name": "Slides", "icon": "slides", "line": "Presentations" },
        { "id": "chat", "name": "Chat", "icon": "chat", "line": "Unread messages" },
        { "id": "docs", "name": "Docs", "icon": "docs", "line": "Documents" },
        { "id": "sheets", "name": "Sheets", "icon": "sheets", "line": "Spreadsheets" }
    ]

    function info(id) {
        var all = root.services || ({})
        return all[id] || ({})
    }

    function mode(id) {
        var s = root.info(id)
        if (s.needs_permission)
            return "reconnect"
        if (s.granted && s.enabled)
            return "on"
        if (s.granted)
            return "turnon"
        return "signin"
    }

    function actionText(id) {
        var m = root.mode(id)
        if (m === "reconnect")
            return "Reconnect"
        if (m === "on")
            return "Turn off"
        if (m === "turnon")
            return "Turn on"
        return "Connect"
    }

    function manageStatus(id) {
        var m = root.mode(id)
        if (m === "on")
            return "Connected"
        if (m === "turnon")
            return "Turned off"
        return ""
    }

    function connectedCount() {
        var n = 0
        var i
        for (i = 0; i < root.catalog.length; i++)
            if (root.mode(root.catalog[i].id) === "on")
                n++
        return n
    }

    function rebuild() {
        var q = (root.query || "").toLowerCase().trim()
        var list = []
        var have = []
        var i
        for (i = 0; i < root.catalog.length; i++) {
            var item = root.catalog[i]
            if (!q || item.name.toLowerCase().indexOf(q) !== -1)
                list.push(item)
            if (root.info(item.id).granted)
                have.push(item)
        }
        root.shown = list
        root.installed = have
    }

    function tap(id) {
        if (root.busy)
            return
        if (root.confirming && root.confirming !== id)
            root.confirming = ""
        var m = root.mode(id)
        if (m === "on") {
            root.confirming = id
            return
        }
        if (m === "turnon") {
            assistant.actionTriggered("driver_google_enable", ({ "id": root.profileId, "service": id }))
            return
        }
        assistant.actionTriggered("driver_google_connect", ({ "id": root.profileId, "service": id }))
    }

    function confirmOff(id) {
        assistant.actionTriggered("driver_google_disable", ({ "id": root.profileId, "service": id }))
        root.confirming = ""
    }

    function cancelOff() {
        root.confirming = ""
    }

    function openManage() { root.managing = true; root.detail = ""; root.disconnecting = false }
    function closeManage() { root.managing = false; root.detail = ""; root.disconnecting = false }
    function openService(id) { root.detail = id; root.confirming = ""; root.disconnecting = false }

    function confirmDisconnect() {
        assistant.actionTriggered("driver_google_disconnect", ({ "id": root.profileId }))
        root.disconnecting = false
        root.detail = ""
    }

    onQueryChanged: rebuild()
    onServicesChanged: rebuild()
    Component.onCompleted: rebuild()

    Flickable {
        anchors.fill: parent
        contentHeight: col.implicitHeight
        clip: true
        Column {
            id: col
            width: parent.width
            spacing: 16

            Item {
                width: parent.width
                height: 84
                visible: !root.managing
                Text {
                    id: appsTitle
                    objectName: "appsTitle"
                    text: "Apps"
                    textFormat: Text.PlainText
                    color: Theme.text
                    font.family: Theme.familyDisplay
                    font.pixelSize: 32
                    font.weight: Font.Medium
                    anchors.left: parent.left
                    anchors.verticalCenter: parent.verticalCenter
                }
                Item {
                    anchors.right: parent.right
                    anchors.verticalCenter: parent.verticalCenter
                    width: Math.max(summary.implicitWidth, signedIn.implicitWidth, 64)
                    height: 64
                    MouseArea {
                        anchors.fill: parent
                        onClicked: root.openManage()
                    }
                    Column {
                        anchors.right: parent.right
                        anchors.verticalCenter: parent.verticalCenter
                        spacing: 2
                        width: parent.width
                        Text {
                            id: summary
                            objectName: "connectedSummary"
                            width: parent.width
                            horizontalAlignment: Text.AlignRight
                            text: root.connectedCount() + " connected ›"
                            textFormat: Text.PlainText
                            color: Theme.textDim
                            font.family: Theme.family
                            font.pixelSize: Theme.fsBody
                        }
                        Text {
                            id: signedIn
                            objectName: "signedInAs"
                            width: parent.width
                            horizontalAlignment: Text.AlignRight
                            visible: text !== ""
                            text: root.email ? ("Signed in as " + root.email) : ""
                            textFormat: Text.PlainText
                            color: Theme.textFaint
                            font.family: Theme.family
                            font.pixelSize: Theme.fsCaption
                        }
                    }
                }
            }

            Row {
                visible: root.managing
                width: parent.width
                height: 64
                spacing: 10
                Item {
                    height: 64
                    width: Math.max(crumb.implicitWidth + 28, 64)
                    Text {
                        id: crumb
                        objectName: "manageCrumb"
                        anchors.verticalCenter: parent.verticalCenter
                        text: "Apps"
                        textFormat: Text.PlainText
                        color: Theme.textDim
                        font.family: Theme.family
                        font.pixelSize: Theme.fsBody
                    }
                    MouseArea { anchors.fill: parent; onClicked: root.closeManage() }
                }
                Text {
                    text: "›"
                    textFormat: Text.PlainText
                    color: Theme.textFaint
                    font.family: Theme.family
                    font.pixelSize: Theme.fsBody
                }
                Text {
                    text: "Manage"
                    textFormat: Text.PlainText
                    color: Theme.text
                    font.family: Theme.family
                    font.pixelSize: Theme.fsBody
                }
            }
            Text {
                objectName: "manageTitle"
                visible: root.managing
                text: "Manage apps"
                textFormat: Text.PlainText
                color: Theme.text
                font.family: Theme.familyDisplay
                font.pixelSize: 32
                font.weight: Font.Medium
            }
            Text {
                objectName: "manageSignedIn"
                visible: root.managing && text !== ""
                text: root.email ? ("Signed in as " + root.email) : ""
                textFormat: Text.PlainText
                color: Theme.textFaint
                font.family: Theme.family
                font.pixelSize: Theme.fsCaption
            }

            TextField {
                objectName: "searchApps"
                visible: !root.managing
                width: parent.width
                height: 64
                placeholderText: "Search apps"
                color: Theme.text
                placeholderTextColor: Theme.textFaint
                font.family: Theme.family
                font.pixelSize: Theme.fsBody
                text: root.query
                onTextChanged: root.query = text
                background: Rectangle {
                    radius: 18
                    color: Qt.rgba(1, 1, 1, 0.06)
                    border.width: 1
                    border.color: Theme.hairline
                }
            }

            Text {
                objectName: "googleWait"
                visible: root.busy
                width: parent.width
                text: root.qrUrl !== "" ? "Scan with your phone to sign in to Google" : "Waiting for Google…"
                textFormat: Text.PlainText
                color: Theme.text
                font.family: Theme.family
                font.pixelSize: Theme.fsBody
            }
            Rectangle {
                objectName: "googleQrCard"
                visible: root.busy && root.qrImage !== ""
                width: 228
                height: 228
                radius: 16
                color: "#FFFFFF"
                Image {
                    objectName: "googleQrImage"
                    anchors.centerIn: parent
                    width: 204
                    height: 204
                    fillMode: Image.PreserveAspectFit
                    smooth: false
                    source: root.qrImage
                }
            }
            Text {
                objectName: "googleQrUrlText"
                visible: root.busy && root.qrUrl !== ""
                width: parent.width
                wrapMode: Text.WrapAnywhere
                text: root.qrUrl
                textFormat: Text.PlainText
                color: Theme.textDim
                font.family: Theme.family
                font.pixelSize: Theme.fsCaption
            }
            Row {
                visible: root.busy
                spacing: 12
                PillButton {
                    objectName: "googleCopyUrl"
                    visible: root.qrUrl !== ""
                    text: "Copy URL"
                    onClicked: assistant.copyText(root.qrUrl)
                }
                PillButton {
                    objectName: "googleWaitCancel"
                    text: "Cancel"
                    onClicked: assistant.actionTriggered("driver_google_cancel", ({}))
                }
            }
            Text {
                objectName: "appsError"
                visible: root.errorText !== ""
                width: parent.width
                wrapMode: Text.WordWrap
                text: root.errorText
                textFormat: Text.PlainText
                color: Theme.alert
                font.family: Theme.family
                font.pixelSize: Theme.fsCaption
            }

            Text {
                visible: !root.managing
                text: "Google"
                textFormat: Text.PlainText
                color: Theme.text
                font.family: Theme.family
                font.pixelSize: Theme.fsLead
                font.weight: Font.Medium
            }

            Item {
                visible: !root.managing
                width: parent.width
                height: Math.max(76, Math.ceil(root.shown.length / root.cols) * 86)
                Repeater {
                    model: root.shown
                    delegate: appRow
                }
            }

            Text {
                visible: root.managing
                text: "Installed"
                textFormat: Text.PlainText
                color: Theme.text
                font.family: Theme.family
                font.pixelSize: Theme.fsLead
                font.weight: Font.Medium
            }
            Item {
                visible: root.managing
                width: parent.width
                height: Math.max(76, Math.ceil(root.installed.length / root.cols) * 86)
                Repeater {
                    model: root.managing ? root.installed : []
                    delegate: manageRow
                }
            }

            Column {
                visible: root.managing && root.detail !== ""
                width: parent.width
                spacing: 12
                Text {
                    text: "Turn off?" 
                    textFormat: Text.PlainText
                    color: Theme.text
                    font.family: Theme.family
                    font.pixelSize: Theme.fsBody
                    visible: root.confirming === root.detail
                }
                Row {
                    spacing: 12
                    PillButton {
                        visible: root.mode(root.detail) === "on" && root.confirming !== root.detail
                        text: "Turn off"
                        onClicked: root.tap(root.detail)
                    }
                    PillButton {
                        visible: root.confirming === root.detail
                        text: "Turn off"
                        onClicked: root.confirmOff(root.detail)
                    }
                    PillButton {
                        visible: root.mode(root.detail) === "turnon"
                        text: "Turn on"
                        onClicked: root.tap(root.detail)
                    }
                    PillButton {
                        visible: root.mode(root.detail) === "reconnect"
                        text: "Reconnect"
                        onClicked: root.tap(root.detail)
                    }
                    PillButton {
                        visible: !root.disconnecting
                        text: "Disconnect Google"
                        onClicked: root.disconnecting = true
                    }
                    PillButton {
                        visible: root.disconnecting
                        text: "Disconnect"
                        onClicked: root.confirmDisconnect()
                    }
                }
            }
        }
    }

    Component {
        id: appRow
        Rectangle {
            required property var modelData
            required property int index
            objectName: "app_" + modelData.id
            x: (index % root.cols) * (root.cellW + 16)
            y: Math.floor(index / root.cols) * 86
            width: root.cellW
            height: 76
            clip: true
            radius: 18
            color: Qt.rgba(1, 1, 1, 0.04)
            Item {
                anchors.fill: parent
                anchors.leftMargin: 12
                anchors.rightMargin: 12
                Rectangle {
                    id: tile
                    width: 48
                    height: 48
                    radius: 14
                    color: Qt.rgba(1, 1, 1, 0.06)
                    anchors.left: parent.left
                    anchors.verticalCenter: parent.verticalCenter
                    Icon { anchors.centerIn: parent; name: modelData.icon; size: 28 }
                }
                Row {
                    id: actionsRow
                    anchors.right: parent.right
                    anchors.verticalCenter: parent.verticalCenter
                    spacing: 8
                    PillButton {
                        objectName: "app_" + modelData.id + "_action"
                        visible: !root.busy && root.confirming !== modelData.id
                        width: visible ? implicitWidth : 0
                        text: root.actionText(modelData.id)
                        icon: root.mode(modelData.id) === "signin" ? "gmark" : ""
                        primary: root.mode(modelData.id) === "signin"
                        onClicked: root.tap(modelData.id)
                    }
                    PillButton {
                        objectName: "app_" + modelData.id + "_confirm"
                        visible: root.confirming === modelData.id
                        width: visible ? implicitWidth : 0
                        text: "Turn off"
                        onClicked: root.confirmOff(modelData.id)
                    }
                    PillButton {
                        objectName: "app_" + modelData.id + "_cancel"
                        visible: root.confirming === modelData.id
                        width: visible ? implicitWidth : 0
                        text: "Cancel"
                        onClicked: root.cancelOff()
                    }
                }
                Column {
                    anchors.left: tile.right
                    anchors.leftMargin: 12
                    anchors.right: actionsRow.left
                    anchors.rightMargin: 12
                    anchors.verticalCenter: parent.verticalCenter
                    spacing: 2
                    Row {
                        width: parent.width
                        spacing: 8
                        Text {
                            id: appName
                            width: Math.min(implicitWidth, Math.max(0, parent.width - connectedMark.width - 8))
                            text: modelData.name
                            textFormat: Text.PlainText
                            color: Theme.text
                            font.family: Theme.family
                            font.pixelSize: Theme.fsBody
                            font.weight: Font.Medium
                            elide: Text.ElideRight
                        }
                        Rectangle {
                            id: connectedMark
                            visible: connectedLabel.text !== ""
                            width: visible ? connectedLabel.implicitWidth + 22 : 0
                            height: 28
                            radius: height / 2
                            color: Qt.rgba(0.30, 1.0, 0.71, 0.22)
                            anchors.verticalCenter: parent.verticalCenter
                            Text {
                                id: connectedLabel
                                objectName: "app_" + modelData.id + "_connected"
                                anchors.centerIn: parent
                                text: root.mode(modelData.id) === "on" ? "Connected" : ""
                                textFormat: Text.PlainText
                                color: Theme.ok
                                font.family: Theme.family
                                font.pixelSize: Theme.fsCaption
                            }
                        }
                    }
                    Text {
                        width: parent.width
                        text: modelData.line
                        textFormat: Text.PlainText
                        color: Theme.textDim
                        font.family: Theme.family
                        font.pixelSize: Theme.fsCaption
                        elide: Text.ElideRight
                    }
                }
            }
        }
    }

    Component {
        id: manageRow
        Rectangle {
            required property var modelData
            required property int index
            objectName: "manage_" + modelData.id
            x: (index % root.cols) * (root.cellW + 16)
            y: Math.floor(index / root.cols) * 86
            width: root.cellW
            height: 76
            radius: 18
            color: root.detail === modelData.id ? Qt.rgba(1, 1, 1, 0.08) : Qt.rgba(1, 1, 1, 0.04)
            Row {
                anchors.fill: parent
                anchors.leftMargin: 12
                anchors.rightMargin: 12
                spacing: 12
                Rectangle {
                    width: 48
                    height: 48
                    radius: 14
                    color: Qt.rgba(1, 1, 1, 0.06)
                    anchors.verticalCenter: parent.verticalCenter
                    Icon { anchors.centerIn: parent; name: modelData.icon; size: 28 }
                }
                Column {
                    width: parent.width - 48 - statusMark.implicitWidth - 48
                    anchors.verticalCenter: parent.verticalCenter
                    spacing: 2
                    Text {
                        width: parent.width
                        text: modelData.name
                        textFormat: Text.PlainText
                        color: Theme.text
                        font.family: Theme.family
                        font.pixelSize: Theme.fsBody
                        font.weight: Font.Medium
                        elide: Text.ElideRight
                    }
                    Text {
                        width: parent.width
                        text: modelData.line
                        textFormat: Text.PlainText
                        color: Theme.textDim
                        font.family: Theme.family
                        font.pixelSize: Theme.fsCaption
                        elide: Text.ElideRight
                    }
                }
                Row {
                    id: statusMark
                    anchors.verticalCenter: parent.verticalCenter
                    spacing: 8
                    Text {
                        text: root.mode(modelData.id) === "on" ? "✓" : ""
                        textFormat: Text.PlainText
                        color: Theme.ok
                        font.pixelSize: Theme.fsBody
                        visible: text !== ""
                        anchors.verticalCenter: parent.verticalCenter
                    }
                    Text {
                        objectName: "manage_" + modelData.id + "_status"
                        text: root.manageStatus(modelData.id)
                        textFormat: Text.PlainText
                        color: root.mode(modelData.id) === "on" ? Theme.ok : Theme.textDim
                        font.family: Theme.family
                        font.pixelSize: Theme.fsBody
                        anchors.verticalCenter: parent.verticalCenter
                    }
                }
            }
            MouseArea { anchors.fill: parent; onClicked: root.openService(modelData.id) }
        }
    }
}
