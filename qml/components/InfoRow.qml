import QtQuick
import ".."

Item {
    id: root
    property string icon
    property string label
    property string value
    property bool divider: true
    property color iconColor: Theme.iconInk
    property bool plain: false
    implicitHeight: 56

    Icon { id: ic; name: root.icon; size: 30; color: root.iconColor
           x: 22; anchors.verticalCenter: parent.verticalCenter }
    Text {
        x: 80; anchors.verticalCenter: parent.verticalCenter
        width: parent.width - x - 20; elide: Text.ElideRight
        visible: !root.plain
        textFormat: Text.StyledText
        text: root.plain ? "" : "<font color='" + Theme.textDim + "'>" + root.label + "</font>&nbsp;&nbsp;" + root.value
        color: Theme.text
        font.family: Theme.family; font.pixelSize: 23; font.features: { "tnum": 1 }
    }
    Text {
        visible: root.plain
        x: 80; anchors.verticalCenter: parent.verticalCenter
        width: parent.width - x - 20; elide: Text.ElideRight
        textFormat: Text.PlainText
        text: root.label + "  " + root.value
        color: Theme.text
        font.family: Theme.family; font.pixelSize: 23
    }
    Rectangle {
        visible: root.divider
        anchors.bottom: parent.bottom; x: 20; width: parent.width - 40; height: 1
        color: Theme.hairline
    }
}
