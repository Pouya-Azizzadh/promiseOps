{{- define "promiseops.digest" -}}
{{- $d := .Values.image.digest | default "" | toString -}}
{{- if not (regexMatch "^sha256:[0-9a-f]{64}$" $d) -}}
{{- fail "image.digest is required and must be sha256: followed by 64 lowercase hex characters (images are pinned by digest, never by tag)" -}}
{{- end -}}
{{- $d -}}
{{- end -}}

{{- define "promiseops.image" -}}
{{- printf "%s@%s" .Values.image.repository (include "promiseops.digest" .) -}}
{{- end -}}

{{- define "promiseops.shortDigest" -}}
{{- trimPrefix "sha256:" (include "promiseops.digest" .) | trunc 12 -}}
{{- end -}}

{{- define "promiseops.selectorLabels" -}}
app.kubernetes.io/name: promiseops
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end -}}

{{- define "promiseops.labels" -}}
{{ include "promiseops.selectorLabels" . }}
app.kubernetes.io/version: {{ include "promiseops.shortDigest" . | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end -}}

{{- define "promiseops.podSpecCommon" -}}
{{- with .Values.serviceAccount.name }}
serviceAccountName: {{ . | quote }}
{{- end }}
automountServiceAccountToken: false
{{- with .Values.imagePullSecret }}
imagePullSecrets:
  - name: {{ . | quote }}
{{- end }}
securityContext:
  runAsNonRoot: true
  runAsUser: 10001
  runAsGroup: 10001
  fsGroup: 10001
  seccompProfile:
    type: RuntimeDefault
{{- end -}}

{{- /* Context: dict "root" <chart root> and optional "extraEnv" (list of name/value; the API Deployment passes api.extraEnv).
       An extra entry replaces a fixed entry of the same name, so no name appears twice in the env list. */ -}}
{{- define "promiseops.containerCommon" -}}
{{- $root := .root -}}
{{- $names := list -}}
{{- range .extraEnv }}{{ $names = append $names .name }}{{ end -}}
image: {{ include "promiseops.image" $root | quote }}
imagePullPolicy: {{ $root.Values.image.pullPolicy }}
securityContext:
  allowPrivilegeEscalation: false
  readOnlyRootFilesystem: true
  capabilities:
    drop: ["ALL"]
{{- with $root.Values.runtimeConfigSecret }}
envFrom:
  - secretRef:
      name: {{ . | quote }}
{{- end }}
env:
{{- if not (has "PROMISEOPS_RELEASE_DIR" $names) }}
  - name: PROMISEOPS_RELEASE_DIR
    value: /opt/promiseops/release
{{- end }}
{{- if not (has "OMP_NUM_THREADS" $names) }}
  - name: OMP_NUM_THREADS
    value: "1"
{{- end }}
{{- if $root.Values.asOf }}
  - name: PROMISEOPS_AS_OF
    value: {{ $root.Values.asOf | quote }}
{{- end }}
{{- if $root.Values.apiKeySecret.name }}
  - name: PROMISEOPS_API_KEY
    valueFrom:
      secretKeyRef:
        name: {{ $root.Values.apiKeySecret.name | quote }}
        key: {{ required "apiKeySecret.key is required when apiKeySecret.name is set" $root.Values.apiKeySecret.key | quote }}
{{- end }}
{{- if $root.Values.databaseUrlSecret.name }}
  - name: PROMISEOPS_DATABASE_URL
    valueFrom:
      secretKeyRef:
        name: {{ $root.Values.databaseUrlSecret.name | quote }}
        key: {{ required "databaseUrlSecret.key is required when databaseUrlSecret.name is set" $root.Values.databaseUrlSecret.key | quote }}
{{- end }}
{{- range .extraEnv }}
  - name: {{ required "api.extraEnv entries need a name" .name | quote }}
    value: {{ if kindIs "invalid" .value }}""{{ else }}{{ .value | toString | quote }}{{ end }}
{{- end }}
volumeMounts:
  - name: tmp
    mountPath: /tmp
{{- end -}}

{{- define "promiseops.tmpVolume" -}}
- name: tmp
  emptyDir:
    sizeLimit: {{ .Values.api.tmpSizeLimit }}
{{- end -}}
