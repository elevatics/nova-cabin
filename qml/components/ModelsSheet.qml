import QtQuick
import ".."

// Provider rows are read from the running assistant. The model list is the only control,
// and it is applied on the next turn. Speech recognition and the wake word are display only.
Item {
    id: root
    property var models: ({})
    property var connections: ({})
    readonly property var ollamaInfo: (root.connections && root.connections.ollama) || ({})
    readonly property var sttInfo: (root.connections && root.connections.stt) || ({})
    readonly property var periphInfo: (root.connections && root.connections.peripheral) || ({})
    readonly property var devInfo: (periphInfo && periphInfo.devices) || ({})

    function choose(model) {
        assistant.actionTriggered("driver_model_select", ({ "model": model }))
    }

    function badgeColor(st) {
        if (st === "ok") return Theme.ok
        if (st === "warn" || st === "degraded") return Theme.action
        return Theme.alert
    }

    Flickable {
        anchors.fill: parent
        contentHeight: col.implicitHeight
        clip: true
        Column {
            id: col
            width: parent.width
            spacing: 14

            Repeater {
                model: [
                    { "key": "llm", "label": "LLM" },
                    { "key": "stt", "label": "STT" },
                    { "key": "tts", "label": "TTS" }
                ]
                delegate: Row {
                    required property var modelData
                    width: col.width
                    height: 64
                    spacing: 16
                    Text {
                        width: 88
                        text: modelData.label
                        textFormat: Text.PlainText
                        color: Theme.textDim
                        font.family: Theme.family
                        font.pixelSize: Theme.fsBody
                        anchors.verticalCenter: parent.verticalCenter
                    }
                    Text {
                        objectName: "prov_" + modelData.key
                        width: parent.width - 104
                        text: (assistant && assistant.providers && assistant.providers[modelData.key])
                              ? assistant.providers[modelData.key] : "—"
                        textFormat: Text.PlainText
                        color: Theme.text
                        font.family: Theme.family
                        font.pixelSize: Theme.fsBody
                        elide: Text.ElideRight
                        anchors.verticalCenter: parent.verticalCenter
                    }
                }
            }

            Row {
                width: parent.width
                height: 64
                spacing: 16
                Text {
                    width: 220
                    text: "Speech recognition"
                    textFormat: Text.PlainText
                    color: Theme.textDim
                    font.family: Theme.family
                    font.pixelSize: Theme.fsBody
                    anchors.verticalCenter: parent.verticalCenter
                }
                Text {
                    objectName: "asrValue"
                    text: (root.models && root.models.stt_provider) ? root.models.stt_provider : "—"
                    textFormat: Text.PlainText
                    color: Theme.text
                    font.family: Theme.family
                    font.pixelSize: Theme.fsBody
                    anchors.verticalCenter: parent.verticalCenter
                }
            }
            Row {
                width: parent.width
                height: 64
                spacing: 16
                Text {
                    width: 220
                    text: "Wake word"
                    textFormat: Text.PlainText
                    color: Theme.textDim
                    font.family: Theme.family
                    font.pixelSize: Theme.fsBody
                    anchors.verticalCenter: parent.verticalCenter
                }
                Text {
                    objectName: "wakeValue"
                    text: (root.models && root.models.wake) ? root.models.wake : "Off"
                    textFormat: Text.PlainText
                    color: Theme.text
                    font.family: Theme.family
                    font.pixelSize: Theme.fsBody
                    anchors.verticalCenter: parent.verticalCenter
                }
            }

            Text {
                text: "Model"
                textFormat: Text.PlainText
                color: Theme.textDim
                font.family: Theme.family
                font.pixelSize: Theme.fsCaption
            }
            Repeater {
                model: (root.models && root.models.choices) ? root.models.choices : []
                delegate: PillButton {
                    required property string modelData
                    required property int index
                    objectName: "modelBtn_" + index
                    text: modelData
                    primary: root.models && root.models.current === modelData
                    onClicked: root.choose(modelData)
                }
            }

            Text {
                objectName: "ollamaTierStatus"
                visible: !!(assistant && assistant.ollamaStatus && assistant.ollamaStatus.total > 0)
                width: col.width
                wrapMode: Text.WordWrap
                text: {
                    var st = (assistant && assistant.ollamaStatus) || ({})
                    var bg = (st.background && st.background.length) ? (" · On-demand: " + st.background.join(", ")) : ""
                    return "Lifecycle: " + (st.state || "idle") + " (" + (st.ready || 0) + "/" + (st.total || 0) + " foreground warmed)" + bg
                }
                textFormat: Text.PlainText
                color: Theme.textDim
                font.family: Theme.family
                font.pixelSize: Theme.fsCaption
            }

            Rectangle { width: col.width; height: 1; color: Theme.hairline }

            Text {
                objectName: "connectionsHeader"
                text: "Connections & Peripherals"
                textFormat: Text.PlainText
                color: Theme.textFaint
                font.family: Theme.family
                font.pixelSize: Theme.fsCaption
                font.capitalization: Font.AllUppercase
            }

            Repeater {
                model: [
                    {
                        "id": "ollama",
                        "label": "Ollama (:11434)",
                        "state": root.ollamaInfo.state || "warn",
                        "detail": (root.ollamaInfo.detail || "Not checked")
                                  + ((root.ollamaInfo.loaded_models && root.ollamaInfo.loaded_models.length)
                                     ? (" [" + root.ollamaInfo.loaded_models.join(", ") + "]") : "")
                    },
                    {
                        "id": "stt",
                        "label": "CUDA STT (:8766)",
                        "state": root.sttInfo.state || "warn",
                        "detail": root.sttInfo.detail || "Not checked"
                    },
                    {
                        "id": "peripheral",
                        "label": "Pi Bridge (" + (root.periphInfo.tls_status || "none") + ")",
                        "state": root.periphInfo.state || "warn",
                        "detail": root.periphInfo.detail || "Local USB peripherals"
                    }
                ]
                delegate: Row {
                    required property var modelData
                    width: col.width
                    height: 44
                    spacing: 12
                    Rectangle {
                        width: 12; height: 12; radius: 6
                        color: root.badgeColor(modelData.state)
                        anchors.verticalCenter: parent.verticalCenter
                    }
                    Text {
                        width: 210
                        text: modelData.label
                        textFormat: Text.PlainText
                        color: Theme.textDim
                        font.family: Theme.family
                        font.pixelSize: Theme.fsCaption + 2
                        anchors.verticalCenter: parent.verticalCenter
                    }
                    Text {
                        objectName: "conn_" + modelData.id
                        width: parent.width - 234
                        text: modelData.detail
                        textFormat: Text.PlainText
                        color: Theme.text
                        font.family: Theme.family
                        font.pixelSize: Theme.fsCaption + 2
                        elide: Text.ElideRight
                        anchors.verticalCenter: parent.verticalCenter
                    }
                }
            }

            Row {
                width: col.width
                spacing: 14
                Repeater {
                    model: [
                        { "key": "gps", "label": "GPS" },
                        { "key": "faceid", "label": "F455" },
                        { "key": "camera", "label": "Cam" },
                        { "key": "audio", "label": "Mic" }
                    ]
                    delegate: Row {
                        required property var modelData
                        spacing: 6
                        readonly property string devState: (root.devInfo && root.devInfo[modelData.key]) ? root.devInfo[modelData.key] : "local"
                        Rectangle {
                            width: 10; height: 10; radius: 5
                            color: (devState === "ok" || devState === "local") ? Theme.ok : (devState === "remote" || devState === "degraded" ? Theme.action : Theme.alert)
                            anchors.verticalCenter: parent.verticalCenter
                        }
                        Text {
                            text: modelData.label + ": " + devState
                            textFormat: Text.PlainText
                            color: Theme.textDim
                            font.family: Theme.family
                            font.pixelSize: Theme.fsCaption
                            anchors.verticalCenter: parent.verticalCenter
                        }
                    }
                }
            }

            DriverField {
                id: piUrlField
                objectName: "piUrlField"
                width: col.width
                placeholder: "Pi Peripheral URL (https://<pi-ip>:8770)"
                text: root.periphInfo.url || ""
                onAccepted: assistant.actionTriggered("driver_conn_test", ({ "url": piUrlField.text }))
            }

            Text {
                visible: !!(root.periphInfo && root.periphInfo.pending_fingerprint)
                objectName: "pendingCertFingerprint"
                width: col.width
                wrapMode: Text.WrapAnywhere
                text: "Pi TLS SHA-256: " + (root.periphInfo.pending_fingerprint || "")
                textFormat: Text.PlainText
                color: Theme.action
                font.family: Theme.family
                font.pixelSize: Theme.fsCaption
            }

            Row {
                width: col.width
                spacing: 12
                PillButton {
                    objectName: "btnTestConnection"
                    text: "Test Connection"
                    enabled: !(root.connections && root.connections.busy)
                    onClicked: assistant.actionTriggered("driver_conn_test", ({ "url": piUrlField.text }))
                }
                PillButton {
                    objectName: "btnTrustPiCert"
                    text: "Trust Pi Cert"
                    primary: !!(root.periphInfo && root.periphInfo.pending_fingerprint)
                    visible: !!(root.periphInfo && root.periphInfo.pending_fingerprint)
                    onClicked: assistant.actionTriggered("driver_conn_trust_cert", ({}))
                }
                PillButton {
                    objectName: "btnRunDoctor"
                    text: "Run Doctor"
                    enabled: !(root.connections && root.connections.busy)
                    onClicked: assistant.actionTriggered("driver_conn_doctor", ({}))
                }
            }

            Text {
                visible: !!(root.connections && root.connections.doctor_summary)
                objectName: "doctorSummaryText"
                width: col.width
                text: "Doctor: " + ((root.connections && root.connections.doctor_summary) || "")
                textFormat: Text.PlainText
                color: Theme.text
                font.family: Theme.family
                font.pixelSize: Theme.fsCaption + 2
            }

            Repeater {
                model: (root.connections && root.connections.doctor_checks) ? root.connections.doctor_checks : []
                delegate: Row {
                    required property var modelData
                    width: col.width
                    spacing: 10
                    Rectangle {
                        width: 10; height: 10; radius: 5
                        color: root.badgeColor(modelData.state || "ok")
                        anchors.verticalCenter: parent.verticalCenter
                    }
                    Text {
                        width: parent.width - 20
                        text: (modelData.name || "") + " — " + (modelData.detail || "")
                        textFormat: Text.PlainText
                        color: Theme.textDim
                        font.family: Theme.family
                        font.pixelSize: Theme.fsCaption
                        elide: Text.ElideRight
                        anchors.verticalCenter: parent.verticalCenter
                    }
                }
            }
        }
    }
}
