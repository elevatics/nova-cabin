import QtQuick
import QtQuick.Layouts
import ".."

// Assistant response. The headline streams as the model speaks; the rich
// block (hero map/image/weather, fact rows, source chips, actions) is built
// from whatever the tools returned — see cabin/tools.py for the card schema.
GlassPanel {
    id: root
    property string headline
    property bool streaming: false
    property var card: ({})
    signal actionTriggered(string key)
    function flash(key) {
        for (let i = 0; i < actionRep.count; ++i)
            if (root.actions[i].key === key) actionRep.itemAt(i).flash()
    }

    readonly property var hero: card && card.hero ? card.hero : null
    readonly property var rows: card && card.rows ? card.rows : []
    readonly property var actions: card && card.actions ? card.actions : []
    readonly property var sources: card && card.sources ? card.sources : []
    readonly property bool jobCard: !!(card && card.kind === "job")
    readonly property bool jobRunning: jobCard && card.state === "running"
    readonly property bool jobDone: jobCard && card.state === "done"
    readonly property var topics: card && card.topics ? card.topics : []
    readonly property var sayChips: card && card.say ? card.say : []
    readonly property var counts: card && card.counts ? card.counts : ({})
    readonly property bool confirmCard: !!(card && card.kind === "confirm")
    readonly property string confirmIcon: {
        const svc = confirmCard ? String(card.service || "") : ""
        return svc === "drive" ? "share" : svc === "gmail" ? "send" : svc === "calendar" ? "calendar"
             : svc === "tasks" ? "clock" : "sparkle"
    }
    readonly property bool rich: rows.length > 0 || hero !== null || (jobRunning && topics.length > 0) || jobDone || confirmCard
    function escapeMarkup(t) {
        return String(t || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    }
    function plainTexts() {
        const out = []
        function walk(it) {
            if (!it) return
            if (it.text) out.push(String(it.text))
            const kids = it.children || []
            for (let i = 0; i < kids.length; ++i) walk(kids[i])
        }
        walk(root)
        return out.join("\n")
    }
    function rowTint(name) {
        if (name === "action") return Theme.action
        if (name === "ok") return Theme.ok
        if (name) return name
        return Theme.iconInk
    }

    implicitHeight: col.implicitHeight + 52
    Behavior on implicitHeight { NumberAnimation { duration: Theme.durSlow; easing.type: Easing.OutCubic } }
    clip: true

    ColumnLayout {
        id: col
        anchors { left: parent.left; right: parent.right; top: parent.top
                  leftMargin: 32; rightMargin: 28; topMargin: 26 }
        spacing: 0

        RowLayout {
            spacing: 22
            Icon { name: "pulse"; size: 50; stroke: 1.8; color: "#9FA8FF"
                   Layout.preferredWidth: 50; Layout.preferredHeight: 50; Layout.leftMargin: -6
                   Layout.alignment: Qt.AlignTop }
            Text {
                Layout.fillWidth: true
                Layout.topMargin: 7
                text: root.escapeMarkup(root.headline) + (root.streaming ? "<font color='" + Theme.accent + "'>&nbsp;▍</font>" : "")
                textFormat: Text.StyledText
                color: Theme.text; wrapMode: Text.Wrap; lineHeight: 1.15
                maximumLineCount: 4; elide: Text.ElideRight
                font.family: Theme.family; font.pixelSize: Theme.fsLead
            }
        }

        // ── rich block ─────────────────────────────────────────
        Item {
            Layout.fillWidth: true
            Layout.preferredHeight: root.rich ? richCol.implicitHeight + 24 : 0
            Behavior on Layout.preferredHeight { NumberAnimation { duration: Theme.durSlow; easing.type: Easing.OutCubic } }
            clip: true
            opacity: root.rich ? 1 : 0
            Behavior on opacity { NumberAnimation { duration: Theme.durSlow } }

            ColumnLayout {
                id: richCol
                y: 24
                width: parent.width
                spacing: 22

                Column {
                    visible: root.jobRunning && root.topics.length > 0
                    Layout.fillWidth: true
                    Layout.leftMargin: 66
                    spacing: 10
                    Repeater {
                        model: root.topics
                        Row {
                            spacing: 14
                            width: parent.width
                            Rectangle {
                                width: 18; height: 18; radius: 9
                                anchors.verticalCenter: parent.verticalCenter
                                color: modelData.state === "done" ? Theme.ok
                                     : modelData.state === "active" ? "transparent" : "transparent"
                                border.width: modelData.state === "done" ? 0 : 2
                                border.color: modelData.state === "active" ? Theme.accentCyan
                                            : modelData.state === "not_covered" ? Theme.alert
                                            : Theme.textDim
                                Canvas {
                                    objectName: "topicTick"
                                    anchors.fill: parent
                                    visible: modelData.state === "done"
                                    onVisibleChanged: requestPaint()
                                    onPaint: {
                                        const ctx = getContext("2d")
                                        ctx.reset()
                                        ctx.strokeStyle = "#06122E"
                                        ctx.lineWidth = 2.2
                                        ctx.lineCap = "round"
                                        ctx.lineJoin = "round"
                                        ctx.beginPath()
                                        ctx.moveTo(width * 0.27, height * 0.52)
                                        ctx.lineTo(width * 0.44, height * 0.68)
                                        ctx.lineTo(width * 0.74, height * 0.34)
                                        ctx.stroke()
                                    }
                                }
                            }
                            Text {
                                text: modelData.title || ""
                                textFormat: Text.PlainText
                                color: modelData.state === "waiting" || modelData.state === "dropped" ? Theme.textDim : Theme.text
                                font.family: Theme.family; font.pixelSize: 22
                                width: parent.width - 32
                                elide: Text.ElideRight
                            }
                        }
                    }
                    Text {
                        visible: !!(root.card && root.card.question)
                        width: parent.width
                        wrapMode: Text.Wrap
                        textFormat: Text.PlainText
                        text: root.card && root.card.question ? root.card.question : ""
                        color: Theme.text
                        font.family: Theme.family; font.pixelSize: 22
                    }
                    Flow {
                        visible: root.sayChips.length > 0
                        width: parent.width
                        spacing: 10
                        Repeater {
                            model: root.sayChips
                            Rectangle {
                                height: 40; radius: 20
                                width: chip.implicitWidth + 28
                                color: Qt.rgba(0.55, 0.63, 1.0, 0.08)
                                border.width: 1; border.color: Theme.hairline
                                Text {
                                    id: chip
                                    anchors.centerIn: parent
                                    text: modelData
                                    textFormat: Text.PlainText
                                    color: Theme.textDim
                                    font.family: Theme.family; font.pixelSize: 16
                                }
                            }
                        }
                    }
                    Text {
                        visible: !!(root.card && root.card.credits)
                        text: root.card && root.card.credits ? root.card.credits : ""
                        textFormat: Text.PlainText
                        color: Theme.textFaint
                        font.family: Theme.family; font.pixelSize: 17
                    }
                }

                Rectangle {
                    visible: root.jobDone
                    Layout.fillWidth: true
                    Layout.leftMargin: 66
                    implicitHeight: doneCol.implicitHeight + 28
                    radius: Theme.radiusInset
                    color: Theme.glassInset
                    border.width: 1; border.color: Theme.hairline
                    Column {
                        id: doneCol
                        anchors.left: parent.left; anchors.right: parent.right
                        anchors.top: parent.top
                        anchors.margins: 16
                        spacing: 12
                        Text {
                            objectName: "jobTitle"
                            width: parent.width
                            text: root.card && root.card.title ? root.card.title : ""
                            textFormat: Text.PlainText
                            wrapMode: Text.Wrap
                            color: Theme.text
                            font.family: Theme.familyDisplay; font.pixelSize: 28; font.weight: Font.Medium
                        }
                        Flow {
                            width: parent.width
                            spacing: 10
                            Repeater {
                                model: [
                                    { n: root.counts.confirmed || 0, label: "confirmed", ink: Theme.ok },
                                    { n: root.counts.single || 0, label: "single", ink: Theme.textDim },
                                    { n: root.counts.conflicting || 0, label: "disagree", ink: Theme.action },
                                    { n: root.counts.unverified || 0, label: "unverified", ink: Theme.textFaint }
                                ]
                                Rectangle {
                                    visible: modelData.n > 0
                                    height: 36; radius: 18
                                    width: countText.implicitWidth + 24
                                    color: "transparent"
                                    border.width: 1; border.color: modelData.ink
                                    Text {
                                        id: countText
                                        anchors.centerIn: parent
                                        text: modelData.n + " " + modelData.label
                                        textFormat: Text.PlainText
                                        color: modelData.ink
                                        font.family: Theme.family; font.pixelSize: 16
                                    }
                                }
                            }
                        }
                    }
                }

                Rectangle {
                    objectName: "confirmBlock"
                    visible: root.confirmCard
                    Layout.fillWidth: true
                    Layout.leftMargin: 66
                    implicitHeight: confirmCol.implicitHeight + 32
                    radius: Theme.radiusInset
                    color: Theme.glassInset
                    border.width: 1; border.color: Theme.hairline
                    Icon {
                        x: 18; y: 18
                        name: root.confirmIcon; size: 40; color: Theme.iconInk
                    }
                    Column {
                        id: confirmCol
                        x: 76; y: 16
                        width: parent.width - 76 - 18
                        spacing: 6
                        Text {
                            objectName: "confirmTarget"
                            width: parent.width
                            text: root.confirmCard ? String(card.target || "") : ""
                            visible: text !== ""
                            textFormat: Text.PlainText
                            elide: Text.ElideRight
                            color: Theme.textDim
                            font.family: Theme.family; font.pixelSize: Theme.fsCaption
                        }
                        Text {
                            objectName: "confirmTitle"
                            width: parent.width
                            text: root.confirmCard ? String(card.title || "") : ""
                            textFormat: Text.PlainText
                            wrapMode: Text.Wrap
                            maximumLineCount: 3; elide: Text.ElideRight
                            color: Theme.text
                            font.family: Theme.familyDisplay; font.pixelSize: 28; font.weight: Font.Medium
                        }
                        Text {
                            objectName: "confirmDetails"
                            width: parent.width
                            text: root.confirmCard ? String(card.details || "") : ""
                            visible: text !== ""
                            textFormat: Text.PlainText
                            wrapMode: Text.Wrap
                            color: Theme.textDim
                            font.family: Theme.family; font.pixelSize: Theme.fsBody
                        }
                        Text {
                            objectName: "googlePrompt"
                            width: parent.width
                            text: root.confirmCard && card.google_prompt ? "Google asks: " + String(card.google_prompt) : ""
                            visible: text !== ""
                            textFormat: Text.PlainText
                            wrapMode: Text.Wrap
                            color: Theme.accentCyan
                            font.family: Theme.family; font.pixelSize: Theme.fsBody
                        }
                    }
                }

                RowLayout {
                    visible: root.confirmCard
                    Layout.leftMargin: 66
                    spacing: 18
                    PillButton {
                        objectName: "confirmYes"
                        Layout.fillWidth: true
                        text: "Yes"; primary: true
                        onClicked: assistant.actionTriggered("workspace_confirm", ({ "answer": "yes" }))
                    }
                    PillButton {
                        objectName: "confirmNo"
                        Layout.fillWidth: true
                        text: "No"
                        onClicked: assistant.actionTriggered("workspace_confirm", ({ "answer": "no" }))
                    }
                }

                RowLayout {
                    Layout.leftMargin: 66
                    spacing: 22

                    // hero: map / photo / weather
                    Item {
                        visible: root.hero !== null
                        Layout.preferredWidth: 392; Layout.preferredHeight: Math.max(196, rowsPanel.implicitHeight)

                        RoundedImage {
                            anchors.fill: parent
                            visible: root.hero && root.hero.kind !== "weather" && root.hero.kind !== "face"
                            radius: Theme.radiusInset
                            source: root.hero && root.hero.source ? root.hero.source : ""
                            overlayBottom: 0.45
                        }
                        MapSurface {
                            anchors.fill: parent
                            visible: root.hero && root.hero.kind === "map" && assistant.mapLive && !assistant.mapOpen
                        }
                        FaceSurface {
                            anchors.fill: parent
                            visible: root.hero && root.hero.kind === "face"
                        }
                        Rectangle {
                            anchors.fill: parent
                            visible: root.hero && root.hero.kind === "face"
                            radius: Theme.radiusInset
                            color: "transparent"
                            border.width: 3
                            border.color: !root.hero ? "#FFFFFF"
                                          : root.hero.state === "verified" ? "#8EF0C4"
                                          : root.hero.state === "failed" ? "#FF6B6B" : "#FFFFFF"
                        }
                        Rectangle {          // weather hero
                            anchors.fill: parent
                            visible: root.hero && root.hero.kind === "weather"
                            radius: Theme.radiusInset
                            gradient: Gradient {
                                GradientStop { position: 0; color: "#2B3C86" }
                                GradientStop { position: 1; color: "#141C46" }
                            }
                            Image { source: Theme.asset("amb_amber.png"); width: 300; height: 300; x: 170; y: -150; opacity: 0.55 }
                            Column {
                                x: 26; anchors.verticalCenter: parent.verticalCenter; spacing: 2
                                Text { text: root.hero ? (root.hero.temp || "") : ""; color: Theme.text
                                       font.family: Theme.familyDisplay; font.pixelSize: 76; font.weight: Font.Light }
                                Text { text: root.hero ? (root.hero.cond || "") : ""; color: Theme.text
                                       font.family: Theme.family; font.pixelSize: 24 }
                                Text { text: root.hero ? (root.hero.detail || "") : ""; color: Theme.textDim
                                       font.family: Theme.family; font.pixelSize: 18; topPadding: 6 }
                            }
                        }
                        Rectangle {          // place label pill
                            visible: root.hero && !!root.hero.label && root.hero.kind !== "weather"
                            x: 14; anchors.bottom: parent.bottom; anchors.bottomMargin: 14
                            height: 36; radius: 18
                            width: Math.min(lbl.implicitWidth + 44, parent.width - 28)
                            color: Qt.rgba(0.04, 0.06, 0.16, 0.72)
                            border.width: 1; border.color: Qt.rgba(1, 1, 1, 0.14)
                            Rectangle { width: 8; height: 8; radius: 4; color: Theme.action; x: 15
                                        anchors.verticalCenter: parent.verticalCenter }
                            Text { id: lbl; x: 31; width: parent.width - 44; anchors.verticalCenter: parent.verticalCenter
                                   text: root.hero ? (root.hero.label || "") : ""; elide: Text.ElideRight
                                   color: Theme.text; font.family: Theme.family; font.pixelSize: 18; font.weight: Font.Medium }
                        }
                        Rectangle { anchors.fill: parent; radius: Theme.radiusInset; color: "transparent"
                                    border.width: 1; border.color: Qt.rgba(1, 1, 1, 0.12) }
                    }

                    Rectangle {
                        id: rowsPanel
                        visible: root.rows.length > 0 && !(root.jobRunning && root.topics.length > 0)
                        Layout.fillWidth: true
                        Layout.preferredHeight: root.hero ? Math.max(196, implicitHeight) : implicitHeight
                        implicitHeight: 46 * Math.min(root.rows.length, 4) + 12
                        radius: Theme.radiusInset
                        color: Theme.glassInset
                        border.width: 1; border.color: Theme.hairline
                        ListView {
                            id: rowsList
                            objectName: "resultRows"
                            anchors.fill: parent; anchors.margins: 6
                            clip: true
                            readonly property bool movingCar: typeof assistant !== "undefined" && !!(assistant && assistant.isDriving)
                            interactive: !movingCar && contentHeight > height
                            model: movingCar ? root.rows.slice(0, 4) : root.rows
                            boundsBehavior: Flickable.StopAtBounds
                            onModelChanged: positionViewAtBeginning()
                            delegate: InfoRow {
                                width: rowsList.width; height: 46
                                icon: modelData.icon || "sparkle"; label: modelData.label || ""
                                value: modelData.value || ""
                                plain: root.jobCard || root.card.kind === "contacts"
                                iconColor: root.rowTint(modelData.tint || "")
                                divider: index < rowsList.count - 1
                                opacity: root.rich ? 1 : 0
                                Behavior on opacity { NumberAnimation { duration: Theme.durMed } }
                            }
                        }
                        Rectangle {
                            visible: rowsList.interactive
                            width: 4; radius: 2; color: Theme.textDim
                            x: parent.width - 9
                            y: 6 + rowsList.height * rowsList.visibleArea.yPosition
                            height: rowsList.height * rowsList.visibleArea.heightRatio
                        }
                    }
                }

                Flow {       // sources
                    visible: root.sources.length > 0
                    Layout.leftMargin: 66; Layout.fillWidth: true
                    spacing: 10
                    Text { text: "Sources"; color: Theme.textFaint; font.family: Theme.family; font.pixelSize: 17
                           height: 32; verticalAlignment: Text.AlignVCenter; rightPadding: 4 }
                    Repeater {
                        model: root.sources
                        Rectangle {
                            height: 32; radius: 16; width: st.implicitWidth + 28
                            color: Qt.rgba(0.55, 0.63, 1.0, 0.08); border.width: 1; border.color: Theme.hairline
                            Text { id: st; anchors.centerIn: parent; text: modelData; textFormat: Text.PlainText; color: Theme.textDim
                                   font.family: Theme.family; font.pixelSize: 16 }
                        }
                    }
                }

                RowLayout {
                    visible: root.actions.length > 0
                    Layout.leftMargin: 66
                    spacing: 18
                    Repeater {
                        id: actionRep
                        model: root.actions
                        PillButton {
                            Layout.fillWidth: true
                            text: modelData.text; icon: modelData.icon || ""; primary: !!modelData.primary
                            onClicked: root.actionTriggered(modelData.key)
                        }
                    }
                }

                // a picture under the buttons (the route to the shop on a paid receipt)
                RoundedImage {
                    visible: !!(card && card.below && card.below.source)
                    Layout.leftMargin: 66
                    Layout.fillWidth: true
                    Layout.preferredHeight: visible ? 220 : 0
                    radius: Theme.radiusInset
                    source: card && card.below ? (card.below.source || "") : ""
                    overlayBottom: 0.0
                }
            }
        }
    }
}
