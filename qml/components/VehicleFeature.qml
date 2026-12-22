pragma ComponentBehavior: Bound
import QtQuick
import ".."

Rectangle {
    id: root
    required property var feature
    signal edited(var value)

    readonly property var current: feature.value
    readonly property string kind: current == null ? "read" : feature.kind
    readonly property bool writable: !!feature.action && feature.kind !== "read" && feature.kind !== "gauge"
    readonly property real low: feature.min ?? 0
    readonly property real high: feature.max ?? 100
    readonly property real increment: feature.step > 0 ? feature.step : 1
    readonly property int decimals: (String(increment).split(".")[1] || "").length
    readonly property string display: current == null ? "Unavailable"
        : typeof current === "boolean" ? (current ? "On" : "Off")
        : (kind === "step" ? Number(current).toFixed(decimals) : String(current)) + (feature.unit || "")

    function snap(value: real): real {
        const rounded = low + Math.round((value - low) / increment) * increment
        return Math.max(low, Math.min(high, Number(rounded.toFixed(decimals))))
    }

    function submit(value: var) {
        if (writable && current != null && value !== current)
            edited(value)
    }

    implicitWidth: 344
    implicitHeight: 180
    radius: 20
    border.color: "#2e8ca6ff"
    gradient: Gradient {
        GradientStop { position: 0; color: "#991a2556" }
        GradientStop { position: 1; color: "#a60b1230" }
    }

    component Label: Text {
        font.family: Theme.family
        font.weight: Font.DemiBold
        color: Theme.text
        elide: Text.ElideRight
        verticalAlignment: Text.AlignVCenter
    }

    component Button: Rectangle {
        id: button
        signal activated()
        activeFocusOnTab: enabled
        Accessible.role: Accessible.Button
        Accessible.onPressAction: if (enabled) activated()
        Keys.onSpacePressed: activated()
        Keys.onReturnPressed: activated()
        color: "#2a345c"
        opacity: tap.pressed ? 0.7 : 1
        TapHandler {
            id: tap
            onTapped: button.activated()
        }
        Rectangle {
            anchors.fill: parent
            anchors.margins: -3
            radius: button.radius + 3
            visible: button.activeFocus
            color: "transparent"
            border.width: 2
            border.color: Theme.accentCyan
        }
    }

    Item {
        id: content
        x: 23; y: 19
        width: parent.width - 46
        height: parent.height - 38
        Label {
            id: title
            width: Math.min(implicitWidth, content.width - badge.width - 20)
            height: 24
            text: root.feature.name
            font.pixelSize: 20
            font.weight: Font.Medium
        }
        Rectangle {
            id: badge
            x: title.width + 20; y: 1
            width: accessLabel.implicitWidth + 20; height: 22; radius: 10
            color: root.writable ? "#1f4dffb4" : "#1f4cd6ff"
            Label {
                id: accessLabel
                anchors.centerIn: parent
                text: root.writable ? "R/W" : "R"
                color: root.writable ? Theme.ok : Theme.accentCyan
                font.pixelSize: 13
            }
        }
        Label {
            y: 38; width: parent.width; height: 17
            text: root.feature.hint
            color: Theme.textFaint
            font.pixelSize: 14
            font.weight: Font.Normal
        }

        Loader {
            y: 69; width: parent.width
            enabled: root.writable
            sourceComponent: root.kind === "step" ? stepper
                : root.kind === "toggle" ? toggle
                : root.kind === "segments" || root.kind === "choice" ? segments
                : root.kind === "slider" || root.kind === "gauge" ? meter : reading
        }
    }

    Component {
        id: reading
        Label {
            text: root.display
            font.pixelSize: 30
            color: root.current == null ? Theme.textDim : Theme.text
        }
    }

    Component {
        id: toggle
        Button {
            height: 48; radius: 20
            color: "transparent"
            Accessible.role: Accessible.CheckBox
            Accessible.name: root.feature.name
            Accessible.checkable: true
            Accessible.checked: !!root.current
            onActivated: root.submit(!root.current)
            Label {
                height: parent.height
                text: root.current ? "On" : "Off"
                font.pixelSize: 30
            }
            Image {
                anchors.right: parent.right
                anchors.verticalCenter: parent.verticalCenter
                width: 76; height: 40
                source: root.current ? Qt.resolvedUrl("vehicle/Toggle.svg") : Qt.resolvedUrl("vehicle/Toggle1.svg")
            }
        }
    }

    Component {
        id: stepper
        Item {
            height: 52
            Label {
                x: 68; width: parent.width - 136; height: parent.height
                text: root.display
                font.pixelSize: 34
            }
            Repeater {
                model: 2
                Button {
                    id: adjuster
                    required property int index
                    x: index ? content.width - width : 0
                    width: 52; height: 52; radius: 26
                    border.color: "#408ca6ff"
                    enabled: index ? root.current < root.high : root.current > root.low
                    Accessible.name: (index ? "Increase " : "Decrease ") + root.feature.name + ", " + root.display
                    onActivated: root.submit(root.snap(Number(root.current) + (index ? 1 : -1) * root.increment))
                    Label {
                        anchors.centerIn: parent
                        text: adjuster.index ? "+" : "−"
                        font.pixelSize: 26
                        font.weight: Font.Medium
                        color: adjuster.enabled ? Theme.text : Theme.textFaint
                    }
                }
            }
        }
    }

    Component {
        id: segments
        Row {
            spacing: 8
            Repeater {
                id: choices
                model: root.kind === "choice" ? root.feature.choices.length : Math.max(0, Math.round((root.high - root.low) / root.increment) + 1)
                Button {
                    id: choice
                    required property int index
                    readonly property var level: root.kind === "choice" ? root.feature.choices[index] : root.snap(root.low + index * root.increment)
                    readonly property bool selected: level === root.current
                    width: (content.width + 8) / choices.count - 8
                    height: 48; radius: 14
                    color: selected ? "#33ffb25e" : "#2a345c"
                    border.color: selected ? "#b3ffb25e" : "transparent"
                    Accessible.role: Accessible.RadioButton
                    Accessible.name: root.feature.name + ", " + caption.text
                    Accessible.checkable: true
                    Accessible.checked: selected
                    onActivated: root.submit(level)
                    Label {
                        id: caption
                        anchors.centerIn: parent
                        text: root.kind === "choice" ? choice.level.charAt(0).toUpperCase() + choice.level.slice(1)
                              : choice.level === 0 ? "Off" : String(choice.level)
                        color: choice.selected ? Theme.action : Theme.textDim
                        font.pixelSize: root.kind === "choice" ? 16 : 18
                        font.weight: Font.Medium
                    }
                }
            }
        }
    }

    Component {
        id: meter
        Item {
            id: slider
            height: 73
            readonly property real span: root.high - root.low
            readonly property real value: drag.pressed ? root.snap(root.low + span * drag.mouseX / width) : Number(root.current)
            enabled: span > 0
            activeFocusOnTab: enabled
            Accessible.role: enabled ? Accessible.Slider : Accessible.ProgressBar
            Accessible.name: root.feature.name + ", " + number.text
            Accessible.onIncreaseAction: adjust(1)
            Accessible.onDecreaseAction: adjust(-1)
            Keys.onRightPressed: adjust(1)
            Keys.onLeftPressed: adjust(-1)
            Keys.onUpPressed: adjust(1)
            Keys.onDownPressed: adjust(-1)
            function adjust(direction: int) {
                if (enabled)
                    root.submit(root.snap(value + direction * root.increment))
            }
            Label {
                id: number
                width: parent.width; height: 31
                text: (root.kind === "slider" && !root.feature.unit ? "Level " : "")
                    + slider.value + (root.feature.unit || "")
                font.pixelSize: 26
            }
            Rectangle {
                y: 48; width: parent.width; height: 10; radius: 5
                color: "#2a345c"
                border.color: slider.activeFocus ? Theme.text : "transparent"
                Rectangle {
                    id: fill
                    width: slider.span > 0 ? parent.width * Math.max(0, Math.min(1, (slider.value - root.low) / slider.span)) : 0
                    height: 10; radius: 5
                    color: Theme.accentCyan
                }
                Image {
                    x: fill.width - 12; y: -7
                    width: 24; height: 24
                    source: Qt.resolvedUrl("vehicle/Ellipse.svg")
                }
            }
            MouseArea {
                id: drag
                y: 29; width: parent.width; height: 48
                onReleased: mouse => root.submit(root.snap(root.low + slider.span * mouse.x / width))
            }
        }
    }
}
