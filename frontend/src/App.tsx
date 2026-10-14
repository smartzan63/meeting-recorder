import { useReducer, useEffect, useCallback, useRef } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { Badge } from '@/components/ui/badge'
import { useWebSocket } from '@/hooks/useWebSocket'
import { RecordPanel } from '@/components/RecordPanel'
import { TranscriptPanel } from '@/components/TranscriptPanel'
import { AudioFilesPanel } from '@/components/AudioFilesPanel'

// --- Types ---

type AppStatus = 'idle' | 'recording' | 'stopped' | 'transcribing' | 'done' | 'error'

type Integrations = {
  confluence: boolean
  notion: boolean
  test_file_path?: string | null
}

// Enrichment result for one speaker label. The name alone cannot say how well
// the transcript supports it, so the backend returns the confidence and the
// line it quoted; the UI shows both rather than silently filling a guess in.
export type SpeakerDetail = {
  name: string
  confidence: 'high' | 'medium' | 'low'
  evidence: string
  off_roster?: boolean
  ambiguous?: boolean
  contested?: boolean
}

type AppState = {
  status: AppStatus
  statusMessage: string
  timerSeconds: number
  // Wall-clock epoch seconds when the current recording started. The timer is
  // derived from this rather than counted up, because browsers throttle
  // setInterval in a backgrounded tab and a counted timer falls behind.
  recordingStartedAt: number | null
  transcript: string
  originalTranscript: string
  transcriptModel: string
  savedWavPath: string | null
  defaultRecordingName: string
  showSaveDialog: boolean
  showProcessPrompt: boolean
  summaryMarkdown: string
  isSummarizing: boolean
  selectedModel: string
  selectedLanguage: string
  translateEnabled: boolean
  history: Array<{ id: string; source: string; model: string; created_at: string; has_summary?: boolean }>
  enrichedSpeakers: Record<string, string>
  speakerDetails: Record<string, SpeakerDetail>
  speakersList: string[]
  isExporting: boolean
  lastExportUrl: string | null
  currentRecordingName: string | null
  integrations: Integrations
  obsConnected: boolean | null
  versions: Array<{ id: string; model: string; created_at: string; has_summary?: boolean }>
  activeVersion: string | null
}

type Model = {
  key: string
  label: string
  default: boolean
  provider?: string
  input_per_1m?: number | null
  audio_per_1m?: number | null
  output_per_1m?: number | null
}

type Provider = { key: string; label: string; primary: boolean }

// --- Actions ---

type Action =
  | { type: 'SET_STATUS'; status: AppStatus; message?: string }
  | { type: 'SET_STATUS_MESSAGE'; message: string }
  | { type: 'TIMER_TICK' }
  | { type: 'TIMER_RESET' }
  | { type: 'TIMER_INIT'; startedAt: number }
  | { type: 'SET_TRANSCRIPT'; text: string; model: string }
  | { type: 'UPDATE_TRANSCRIPT'; text: string }
  | { type: 'OPEN_SAVE_DIALOG'; defaultName: string }
  | { type: 'SET_SAVED_WAV'; path: string }
  | { type: 'HIDE_PROCESS_PROMPT' }
  | { type: 'HIDE_SAVE_DIALOG' }
  | { type: 'SET_SUMMARY'; markdown: string }
  | { type: 'SET_SUMMARIZING'; value: boolean }
  | { type: 'DISMISS_SUMMARY' }
  | { type: 'SET_MODEL'; key: string }
  | { type: 'SET_LANGUAGE'; language: string }
  | { type: 'SET_TRANSLATE'; value: boolean }
  | { type: 'SET_HISTORY'; items: AppState['history'] }
  | { type: 'SET_ENRICHED_SPEAKERS'; speakers: Record<string, string>; details?: Record<string, SpeakerDetail> }
  | { type: 'SET_SPEAKERS_LIST'; list: string[] }
  | { type: 'SET_EXPORTING'; value: boolean }
  | { type: 'SET_EXPORT_RESULT'; url: string | null }
  | { type: 'SET_RECORDING_NAME'; name: string | null }
  | { type: 'SET_INTEGRATIONS'; integrations: Integrations }
  | { type: 'SET_OBS_CONNECTED'; connected: boolean }
  | { type: 'SET_VERSIONS'; versions: AppState['versions']; active: string | null }

// --- Reducer ---

const initialState: AppState = {
  status: 'idle',
  statusMessage: '',
  timerSeconds: 0,
  recordingStartedAt: null,
  transcript: '',
  originalTranscript: '',
  transcriptModel: '',
  savedWavPath: null,
  defaultRecordingName: '',
  showSaveDialog: false,
  showProcessPrompt: false,
  summaryMarkdown: '',
  isSummarizing: false,
  selectedModel: '',
  selectedLanguage: 'auto',
  translateEnabled: false,
  history: [],
  enrichedSpeakers: {},
  speakerDetails: {},
  speakersList: [],
  isExporting: false,
  lastExportUrl: null,
  currentRecordingName: null,
  integrations: { confluence: false, notion: false },
  obsConnected: null,
  versions: [],
  activeVersion: null,
}

function reducer(state: AppState, action: Action): AppState {
  switch (action.type) {
    case 'SET_STATUS': {
      const base = {
        ...state,
        status: action.status,
        statusMessage: action.message ?? state.statusMessage,
      }
      if (action.status === 'idle') {
        return {
          ...base,
          timerSeconds: 0,
          recordingStartedAt: null,
          showSaveDialog: false,
          showProcessPrompt: false,
          statusMessage: '',
        }
      }
      if (action.status === 'recording') {
        return {
          ...base,
          timerSeconds: 0,
          recordingStartedAt: Math.floor(Date.now() / 1000),
          statusMessage: 'Recording…',
        }
      }
      if (action.status === 'stopped') {
        return { ...base, timerSeconds: 0, recordingStartedAt: null, statusMessage: '' }
      }
      if (action.status === 'done') {
        return { ...base, statusMessage: action.message ?? 'Transcript ready.' }
      }
      if (action.status === 'error') {
        return { ...base, statusMessage: action.message ?? 'An error occurred.' }
      }
      return base
    }
    case 'SET_STATUS_MESSAGE':
      return { ...state, statusMessage: action.message }
    case 'TIMER_TICK': {
      if (state.recordingStartedAt === null) return state
      const seconds = Math.max(0, Math.floor(Date.now() / 1000 - state.recordingStartedAt))
      if (seconds === state.timerSeconds) return state
      return { ...state, timerSeconds: seconds }
    }
    case 'TIMER_RESET':
      return { ...state, timerSeconds: 0, recordingStartedAt: null }
    case 'TIMER_INIT':
      return {
        ...state,
        recordingStartedAt: action.startedAt,
        timerSeconds: Math.max(0, Math.floor(Date.now() / 1000 - action.startedAt)),
      }
    case 'SET_TRANSCRIPT':
      return {
        ...state,
        transcript: action.text,
        originalTranscript: action.text,
        transcriptModel: action.model,
        status: 'done',
        statusMessage: 'Transcript ready.',
        showSaveDialog: false,
        showProcessPrompt: false,
        lastExportUrl: null,
        currentRecordingName: null,
        summaryMarkdown: '',
        enrichedSpeakers: {},
        speakerDetails: {},
        speakersList: [],
      }
    case 'UPDATE_TRANSCRIPT':
      return { ...state, transcript: action.text }
    case 'OPEN_SAVE_DIALOG':
      return {
        ...state,
        defaultRecordingName: action.defaultName,
        showSaveDialog: true,
        showProcessPrompt: false,
      }
    case 'SET_SAVED_WAV':
      return {
        ...state,
        savedWavPath: action.path,
        showSaveDialog: false,
        showProcessPrompt: true,
      }
    case 'HIDE_PROCESS_PROMPT':
      return { ...state, showProcessPrompt: false }
    case 'HIDE_SAVE_DIALOG':
      return { ...state, showSaveDialog: false }
    case 'SET_SUMMARY':
      return { ...state, summaryMarkdown: action.markdown, isSummarizing: false }
    case 'SET_SUMMARIZING':
      return { ...state, isSummarizing: action.value }
    case 'DISMISS_SUMMARY':
      return { ...state, summaryMarkdown: '' }
    case 'SET_MODEL':
      return { ...state, selectedModel: action.key }
    case 'SET_LANGUAGE':
      return { ...state, selectedLanguage: action.language }
    case 'SET_TRANSLATE':
      return { ...state, translateEnabled: action.value }
    case 'SET_HISTORY':
      return { ...state, history: action.items }
    case 'SET_ENRICHED_SPEAKERS':
      return { ...state, enrichedSpeakers: action.speakers, speakerDetails: action.details ?? {} }
    case 'SET_SPEAKERS_LIST':
      return { ...state, speakersList: action.list }
    case 'SET_EXPORTING':
      return { ...state, isExporting: action.value }
    case 'SET_EXPORT_RESULT':
      return { ...state, lastExportUrl: action.url }
    case 'SET_RECORDING_NAME':
      return { ...state, currentRecordingName: action.name }
    case 'SET_INTEGRATIONS':
      return { ...state, integrations: action.integrations }
    case 'SET_OBS_CONNECTED':
      return { ...state, obsConnected: action.connected }
    case 'SET_VERSIONS':
      return { ...state, versions: action.versions, activeVersion: action.active }
    default:
      return state
  }
}

// --- API helpers ---

async function apiPost<T>(path: string, body?: unknown): Promise<T> {
  const res = await fetch(path, {
    method: 'POST',
    headers: body ? { 'Content-Type': 'application/json' } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  })
  if (!res.ok) {
    const text = await res.text()
    throw new Error(`${path} failed: ${res.status} ${text}`)
  }
  return res.json() as Promise<T>
}

async function fetchHistory() {
  const res = await fetch('/transcripts')
  if (!res.ok) return []
  return res.json() as Promise<Array<{ id: string; source: string; model: string; created_at: string; has_summary?: boolean }>>
}

async function fetchTranscript(id: string): Promise<{ text: string; meta: { source: string; model: string; created_at: string }; summary?: string; speakers?: Record<string, string>; speakers_list?: string[]; active?: string; versions?: Array<{ id: string; model: string; created_at: string; has_summary?: boolean }> }> {
  const res = await fetch(`/transcripts/${id}`)
  if (!res.ok) throw new Error('Failed to load transcript')
  return res.json()
}

type AudioFilesData = {
  recordings: Array<{ id: string; file: string; size_mb: number; modified: string; processed: boolean; source_file: string | null; source_size_mb: number | null }>
  orphaned_sources: Array<{ file: string; size_mb: number; modified: string }>
  total_mb: number
}

async function fetchAudioFiles(): Promise<AudioFilesData> {
  const res = await fetch('/audio')
  if (!res.ok) return { recordings: [], orphaned_sources: [], total_mb: 0 }
  return res.json()
}

// --- App ---

export default function App() {
  const [state, dispatch] = useReducer(reducer, initialState)
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null)
  const stoppingRef = useRef(false)
  const { lastMessage } = useWebSocket()
  const queryClient = useQueryClient()

  // Fetch models
  const { data: models = [] } = useQuery<Model[]>({
    queryKey: ['models'],
    queryFn: async () => {
      const res = await fetch('/models')
      if (!res.ok) return []
      return res.json()
    },
  })
  const { data: providers = [] } = useQuery<Provider[]>({
    queryKey: ['providers'],
    queryFn: async () => {
      const res = await fetch('/providers')
      return res.ok ? res.json() : []
    },
  })
  const { data: audioFiles = { recordings: [], orphaned_sources: [], total_mb: 0 } } = useQuery<AudioFilesData>({
    queryKey: ['audio-files'],
    queryFn: fetchAudioFiles,
  })

  // Set default model once models load
  useEffect(() => {
    if (models.length > 0 && !state.selectedModel) {
      const def = models.find((m) => m.default) ?? models[0]
      dispatch({ type: 'SET_MODEL', key: def.key })
    }
  }, [models, state.selectedModel])

  // Timer
  useEffect(() => {
    if (state.status === 'recording') {
      timerRef.current = setInterval(() => {
        dispatch({ type: 'TIMER_TICK' })
      }, 1000)
    } else {
      if (timerRef.current !== null) {
        clearInterval(timerRef.current)
        timerRef.current = null
      }
    }
    return () => {
      if (timerRef.current !== null) {
        clearInterval(timerRef.current)
        timerRef.current = null
      }
    }
  }, [state.status])

  // WebSocket message handler
  useEffect(() => {
    if (!lastMessage) return

    if (lastMessage.type === 'status') {
      const serverState = lastMessage.state ?? ''
      const msg = lastMessage.message ?? ''

      if (serverState === 'recording' && (state.status === 'idle' || state.status === 'done')) {
        dispatch({ type: 'SET_STATUS', status: 'recording' })
        if (lastMessage.started_at) {
          dispatch({ type: 'TIMER_INIT', startedAt: lastMessage.started_at })
        }
      } else if (serverState === 'stopped' && state.status !== 'stopped' && state.status !== 'idle') {
        // Edge case: reconnected while user was naming — go back to idle
        dispatch({ type: 'SET_STATUS', status: 'idle' })
      } else if (serverState === 'transcribing') {
        dispatch({ type: 'SET_STATUS', status: 'transcribing', message: msg || 'Transcribing…' })
      } else if (serverState === 'error') {
        dispatch({ type: 'SET_STATUS', status: 'error', message: msg || 'An error occurred.' })
      } else if (serverState === 'done') {
        dispatch({ type: 'SET_STATUS', status: 'done', message: 'Transcript ready.' })
      } else if (serverState === 'idle' && state.status === 'transcribing') {
        dispatch({ type: 'SET_STATUS', status: 'idle' })
      }
    } else if (lastMessage.type === 'obs_status') {
      dispatch({ type: 'SET_OBS_CONNECTED', connected: lastMessage.connected ?? false })
    } else if (lastMessage.type === 'transcript') {
      dispatch({
        type: 'SET_TRANSCRIPT',
        text: lastMessage.text ?? '',
        model: lastMessage.model ?? '',
      })
      if (lastMessage.id) {
        dispatch({ type: 'SET_RECORDING_NAME', name: lastMessage.id })
      }
      if (Array.isArray(lastMessage.speakers_list)) {
        dispatch({ type: 'SET_SPEAKERS_LIST', list: lastMessage.speakers_list })
      }
      if (Array.isArray(lastMessage.versions)) {
        dispatch({
          type: 'SET_VERSIONS',
          versions: lastMessage.versions,
          active: lastMessage.active ?? null,
        })
      }
      // Reprocess clears the displayed summary; new transcript starts without one
      dispatch({ type: 'DISMISS_SUMMARY' })
      // Refresh history and the audio file list (processed flags change)
      void fetchHistory().then((items) => dispatch({ type: 'SET_HISTORY', items }))
      void queryClient.invalidateQueries({ queryKey: ['audio-files'] })
    }
  }, [lastMessage, state.status, queryClient])

  // Load history, integrations, and OBS status on mount
  useEffect(() => {
    void fetchHistory().then((items) => dispatch({ type: 'SET_HISTORY', items }))
    void fetch('/integrations').then((r) => r.ok ? r.json() : null).then((data) => {
      if (data) dispatch({ type: 'SET_INTEGRATIONS', integrations: data })
    })
    void fetch('/obs/status').then((r) => r.ok ? r.json() : null).then((data) => {
      if (data) dispatch({ type: 'SET_OBS_CONNECTED', connected: data.connected })
    })
  }, [])

  // --- Handlers ---

  const handleStartRecording = useCallback(async () => {
    try {
      await apiPost('/recording/start')
      dispatch({ type: 'SET_STATUS', status: 'recording' })
    } catch (err) {
      dispatch({ type: 'SET_STATUS', status: 'error', message: String(err) })
    }
  }, [])

  const handleStopRecording = useCallback(async () => {
    if (stoppingRef.current) return
    stoppingRef.current = true
    try {
      const res = await apiPost<{ state: string; default_name: string }>('/recording/stop')
      dispatch({ type: 'OPEN_SAVE_DIALOG', defaultName: res.default_name })
    } catch (err) {
      dispatch({ type: 'SET_STATUS', status: 'error', message: `Failed to stop: ${(err as Error).message}` })
    } finally {
      stoppingRef.current = false
    }
  }, [])

  const handleSaveRecording = useCallback(async (name: string) => {
    try {
      const res = await apiPost<{ wav_path: string; name: string }>('/recording/save', { name })
      dispatch({ type: 'SET_SAVED_WAV', path: res.wav_path })
      dispatch({ type: 'SET_RECORDING_NAME', name: res.name })
    } catch (err) {
      dispatch({ type: 'SET_STATUS', status: 'error', message: String(err) })
    }
  }, [])

  const handleProcessNow = useCallback(async () => {
    if (!state.savedWavPath) return
    try {
      dispatch({ type: 'HIDE_PROCESS_PROMPT' })
      dispatch({ type: 'SET_STATUS', status: 'transcribing', message: 'Transcribing…' })
      await apiPost('/test/process', {
        file: state.savedWavPath,
        model: state.selectedModel,
        task: state.translateEnabled ? 'translate' : 'transcribe',
        language: state.selectedLanguage,
      })
    } catch (err) {
      dispatch({ type: 'SET_STATUS', status: 'error', message: String(err) })
    }
  }, [state.savedWavPath, state.selectedModel, state.translateEnabled])

  const handleSkipProcess = useCallback(() => {
    dispatch({ type: 'SET_STATUS', status: 'idle' })
  }, [])

  const handleDismissError = useCallback(async () => {
    await apiPost('/reset')
    dispatch({ type: 'SET_STATUS', status: 'idle' })
  }, [])

  const handleCancelSave = useCallback(() => {
    dispatch({ type: 'SET_STATUS', status: 'idle' })
    void apiPost('/reset')
  }, [])

  const handleFileUpload = useCallback(async (file: File) => {
    try {
      dispatch({ type: 'SET_STATUS', status: 'transcribing', message: 'Uploading…' })
      const formData = new FormData()
      formData.append('file', file)
      formData.append('model', state.selectedModel)
      formData.append('task', state.translateEnabled ? 'translate' : 'transcribe')
      formData.append('language', state.selectedLanguage)
      const res = await fetch('/upload', { method: 'POST', body: formData })
      if (!res.ok) {
        const text = await res.text()
        throw new Error(`Upload failed: ${res.status} ${text}`)
      }
      dispatch({ type: 'SET_STATUS_MESSAGE', message: 'Transcribing…' })
    } catch (err) {
      dispatch({ type: 'SET_STATUS', status: 'error', message: String(err) })
    }
  }, [state.selectedModel, state.selectedLanguage, state.translateEnabled])

  const handleEnrichAndSummarize = useCallback(async () => {
    if (!state.transcript) return
    dispatch({ type: 'SET_SUMMARIZING', value: true })
    try {
      // Start from the display transcript — user-edited names already applied here.
      // Enrichment can only fill in remaining SPEAKER_XX tags (unnamed speakers).
      let textForSummary = state.transcript

      // Step 1: enrich — never throws, gracefully returns {} on failure
      try {
        const enrichRes = await apiPost<{ speakers: Record<string, string>; speaker_details?: Record<string, SpeakerDetail> }>('/enrich', { text: state.originalTranscript || state.transcript, model: state.selectedModel })
        // Details can arrive for labels that produced no confident name — those
        // still need to reach the UI so it can show why the field stayed blank.
        if (enrichRes.speaker_details && Object.keys(enrichRes.speaker_details).length > 0) {
          dispatch({ type: 'SET_ENRICHED_SPEAKERS', speakers: enrichRes.speakers ?? {}, details: enrichRes.speaker_details })
        }
        if (enrichRes.speakers && Object.keys(enrichRes.speakers).length > 0) {

          // Apply enrichment on top of the user-edited transcript so user edits win.
          // Any SPEAKER_XX already replaced by the user won't be in state.transcript,
          // so enrichment only fills in tags for speakers the user hasn't named yet.
          let enriched = state.transcript
          for (const [tag, name] of Object.entries(enrichRes.speakers)) {
            if (name.trim()) enriched = enriched.replaceAll(tag, name.trim())
          }
          textForSummary = enriched
        }
      } catch {
        // Enrichment failure is non-fatal — continue to summarize
      }

      // Step 2: summarize using enriched text
      const res = await apiPost<{ summary: string }>('/summarize', {
        text: textForSummary,
        model: state.selectedModel,
        ...(state.currentRecordingName ? { name: state.currentRecordingName } : {}),
      })
      dispatch({ type: 'SET_SUMMARY', markdown: res.summary })
    } catch (err) {
      dispatch({ type: 'SET_SUMMARIZING', value: false })
      dispatch({ type: 'SET_STATUS', status: 'error', message: String(err) })
    }
  }, [state.transcript, state.originalTranscript, state.currentRecordingName])

  const handleSpeakersPersist = useCallback(async (speakers: Record<string, string>) => {
    if (!state.currentRecordingName) return
    await fetch(`/transcripts/${state.currentRecordingName}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ speakers }),
    })
  }, [state.currentRecordingName])

  const handleSummaryDismiss = useCallback(() => {
    dispatch({ type: 'DISMISS_SUMMARY' })
  }, [])

  const handleDeleteHistory = useCallback(async (id: string) => {
    const res = await fetch(`/transcripts/${id}`, { method: 'DELETE' })
    if (!res.ok) throw new Error(`Delete failed: ${res.status}`)
    const items = await fetchHistory()
    dispatch({ type: 'SET_HISTORY', items })
  }, [])

  const handleReprocess = useCallback(async (provider: string, model: string, language: string) => {
    if (!state.currentRecordingName) return
    try {
      const res = await fetch(`/transcripts/${state.currentRecordingName}/reprocess`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ provider, model, language }),
      })
      if (!res.ok) {
        const err = await res.json().catch(() => ({ error: `HTTP ${res.status}` }))
        throw new Error(err.error || 'Reprocess failed')
      }
      // Pipeline runs in background — WebSocket status messages will drive the UI.
      // Clear the currently shown summary so it doesn't linger against a new transcript.
      dispatch({ type: 'DISMISS_SUMMARY' })
    } catch (err) {
      dispatch({ type: 'SET_STATUS', status: 'error', message: String(err) })
    }
  }, [state.currentRecordingName])

  const handleProcessAudio = useCallback(async (id: string, provider: string, model: string, language: string) => {
    try {
      const res = await fetch(`/transcripts/${encodeURIComponent(id)}/reprocess`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ provider, model, language }),
      })
      if (!res.ok) {
        const err = await res.json().catch(() => ({ error: `HTTP ${res.status}` }))
        throw new Error(err.error || 'Process failed')
      }
      // Pipeline runs in background — WebSocket status messages will drive the UI,
      // and the transcript message refreshes the audio file list.
    } catch (err) {
      dispatch({ type: 'SET_STATUS', status: 'error', message: String(err) })
    }
  }, [])

  const handleDeleteAudio = useCallback(async (filename: string) => {
    const res = await fetch(`/audio/${encodeURIComponent(filename)}`, { method: 'DELETE' })
    if (!res.ok) {
      const err = await res.json().catch(() => ({ error: `HTTP ${res.status}` }))
      throw new Error(err.error || 'Delete failed')
    }
    await queryClient.invalidateQueries({ queryKey: ['audio-files'] })
  }, [queryClient])

  const applyTranscriptData = useCallback((id: string, data: Awaited<ReturnType<typeof fetchTranscript>>) => {
    dispatch({ type: 'SET_TRANSCRIPT', text: data.text, model: data.meta.model })
    dispatch({ type: 'SET_RECORDING_NAME', name: id })
    dispatch({ type: 'SET_SPEAKERS_LIST', list: data.speakers_list ?? [] })
    dispatch({ type: 'SET_ENRICHED_SPEAKERS', speakers: data.speakers ?? {} })
    dispatch({
      type: 'SET_VERSIONS',
      versions: data.versions ?? [],
      active: data.active ?? null,
    })
    if (data.summary) {
      dispatch({ type: 'SET_SUMMARY', markdown: data.summary })
    } else {
      dispatch({ type: 'DISMISS_SUMMARY' })
    }
  }, [])

  const handleLoadHistory = useCallback(async (id: string, _source: string) => {
    try {
      const data = await fetchTranscript(id)
      applyTranscriptData(id, data)
    } catch (err) {
      dispatch({ type: 'SET_STATUS', status: 'error', message: String(err) })
    }
  }, [applyTranscriptData])

  const handleSwitchVersion = useCallback(async (versionId: string) => {
    if (!state.currentRecordingName) return
    try {
      const res = await fetch(`/transcripts/${state.currentRecordingName}/active`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ version: versionId }),
      })
      if (!res.ok) {
        const err = await res.json().catch(() => ({ error: `HTTP ${res.status}` }))
        throw new Error(err.error || 'Switch failed')
      }
      const data = await fetchTranscript(state.currentRecordingName)
      applyTranscriptData(state.currentRecordingName, data)
      const items = await fetchHistory()
      dispatch({ type: 'SET_HISTORY', items })
    } catch (err) {
      dispatch({ type: 'SET_STATUS', status: 'error', message: String(err) })
    }
  }, [state.currentRecordingName, applyTranscriptData])

  const handleTranscriptChange = useCallback((text: string) => {
    dispatch({ type: 'UPDATE_TRANSCRIPT', text })
  }, [])

  const handleExport = useCallback(async (destination: 'confluence' | 'notion') => {
    dispatch({ type: 'SET_EXPORTING', value: true })
    try {
      const title = state.currentRecordingName || 'Meeting Transcript'

      // When we have a saved recording ID, let the backend load originalTranscript + speakers
      // and apply substitution server-side so exports always reflect the latest speaker names.
      const exportBody: Record<string, string> = { destination, title, summary: state.summaryMarkdown }
      if (state.currentRecordingName) {
        exportBody.id = state.currentRecordingName
      } else {
        exportBody.transcript = state.transcript
      }

      const res = await apiPost<{ status: string; url: string }>('/export', exportBody)
      dispatch({ type: 'SET_EXPORT_RESULT', url: res.url })
    } catch (err) {
      dispatch({ type: 'SET_STATUS', status: 'error', message: String(err) })
    } finally {
      dispatch({ type: 'SET_EXPORTING', value: false })
    }
  }, [state.transcript, state.summaryMarkdown, state.currentRecordingName])

  const handleSummaryChange = useCallback((markdown: string) => {
    dispatch({ type: 'SET_SUMMARY', markdown })
    if (state.currentRecordingName) {
      void fetch(`/transcripts/${state.currentRecordingName}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ summary: markdown }),
      })
    }
  }, [state.currentRecordingName])

  const handleLoadTestFile = useCallback(async () => {
    const path = state.integrations.test_file_path
    if (!path) return
    try {
      dispatch({ type: 'SET_STATUS', status: 'transcribing', message: 'Processing test file…' })
      await apiPost('/test/process', { file: path, model: state.selectedModel })
    } catch (err) {
      dispatch({ type: 'SET_STATUS', status: 'error', message: String(err) })
    }
  }, [state.integrations.test_file_path, state.selectedModel])

  const handleObsReconnect = useCallback(async () => {
    try {
      await apiPost('/obs/reconnect')
    } catch {
      // WS broadcast will update the status regardless
    }
  }, [])

  const handleDownload = useCallback(() => {
    const blob = new Blob([state.transcript], { type: 'text/plain' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `${state.currentRecordingName ?? 'transcript'}.txt`
    a.click()
    URL.revokeObjectURL(url)
  }, [state.transcript])

  // Provider label
  const providerLabel = models[0]?.provider === 'azure' ? 'Azure' : 'Gemini'

  const isLoading = state.status === 'transcribing'

  return (
    <div className="dark min-h-screen bg-zinc-950 text-zinc-100 flex flex-col">
      {/* Header */}
      <header className="flex items-center justify-between px-6 py-4 border-b border-border shrink-0">
        <h1 className="text-lg font-medium tracking-wide text-muted-foreground">
          Meeting Recorder
        </h1>
        <div className="flex items-center gap-3">
          <div className="flex items-center gap-1.5" title={state.obsConnected === null ? 'OBS: connecting…' : state.obsConnected ? 'OBS: connected' : 'OBS: not connected'}>
            <span className={`h-2 w-2 rounded-full ${state.obsConnected === null ? 'bg-zinc-500' : state.obsConnected ? 'bg-green-500' : 'bg-red-500'}`} />
            <span className="text-xs text-zinc-500">OBS</span>
          </div>
          <Badge variant="outline">{providerLabel}</Badge>
        </div>
      </header>

      {/* OBS disconnected banner */}
      {state.obsConnected === false && (
        <div className="flex items-center justify-between gap-4 px-6 py-2.5 bg-amber-950/60 border-b border-amber-800/50 text-amber-300 text-sm shrink-0">
          <span>OBS is not connected — recording is unavailable.</span>
          <button
            onClick={() => void handleObsReconnect()}
            className="shrink-0 rounded px-3 py-1 text-xs font-medium bg-amber-800/50 hover:bg-amber-700/60 border border-amber-700/50 transition-colors"
          >
            Reconnect
          </button>
        </div>
      )}

      {/* Two-column layout */}
      <div className="flex flex-col md:flex-row flex-1 min-h-0">
        {/* Record panel */}
        <aside className="w-full md:w-[380px] md:shrink-0 border-b md:border-b-0 md:border-r border-zinc-800 overflow-y-auto">
          <RecordPanel
            status={state.status}
            statusMessage={state.statusMessage}
            timerSeconds={state.timerSeconds}
            models={models}
            selectedModel={state.selectedModel}
            onModelChange={(key) => dispatch({ type: 'SET_MODEL', key })}
            selectedLanguage={state.selectedLanguage}
            onLanguageChange={(language) => dispatch({ type: 'SET_LANGUAGE', language })}
            savedWavPath={state.savedWavPath}
            defaultRecordingName={state.defaultRecordingName}
            showSaveDialog={state.showSaveDialog}
            showProcessPrompt={state.showProcessPrompt}
            onStartRecording={handleStartRecording}
            onStopRecording={handleStopRecording}
            onSaveRecording={handleSaveRecording}
            onProcessNow={handleProcessNow}
            onSkipProcess={handleSkipProcess}
            onFileUpload={handleFileUpload}
            onDismissError={handleDismissError}
            onCancelSave={handleCancelSave}
          />
          {state.integrations.test_file_path && (
            <div className="px-6 pb-4">
              <button
                onClick={() => void handleLoadTestFile()}
                disabled={isLoading}
                className="w-full text-xs text-zinc-500 border border-dashed border-zinc-700 rounded px-3 py-2 hover:border-zinc-500 hover:text-zinc-400 disabled:opacity-40"
              >
                [DEV] Load test file
              </button>
            </div>
          )}
          <div className="px-6 pb-6">
            <AudioFilesPanel
              recordings={audioFiles.recordings}
              orphanedSources={audioFiles.orphaned_sources}
              totalMb={audioFiles.total_mb}
              providers={providers}
              onProcess={handleProcessAudio}
              onDelete={handleDeleteAudio}
              onLoad={(id) => void handleLoadHistory(id, id)}
              busy={isLoading}
            />
          </div>
        </aside>

        {/* Transcript panel */}
        <main className="flex-1 overflow-y-auto p-6">
          <TranscriptPanel
            transcript={state.transcript}
            originalTranscript={state.originalTranscript}
            transcriptModel={state.transcriptModel}
            onTranscriptChange={handleTranscriptChange}
            summaryMarkdown={state.summaryMarkdown}
            onEnrichAndSummarize={handleEnrichAndSummarize}
            enrichedSpeakers={state.enrichedSpeakers}
            speakerDetails={state.speakerDetails}
            speakersList={state.speakersList}
            currentRecordingName={state.currentRecordingName}
            onSpeakersPersist={handleSpeakersPersist}
            onSummaryDismiss={handleSummaryDismiss}
            onSummaryChange={handleSummaryChange}
            isSummarizing={state.isSummarizing}
            history={state.history}
            onLoadHistory={handleLoadHistory}
            onDeleteHistory={handleDeleteHistory}
            isLoading={isLoading}
            isExporting={state.isExporting}
            lastExportUrl={state.lastExportUrl}
            onExport={handleExport}
            onDownload={handleDownload}
            integrations={state.integrations}
            models={models}
            providers={providers}
            onReprocess={handleReprocess}
            versions={state.versions}
            activeVersion={state.activeVersion}
            onSwitchVersion={handleSwitchVersion}
          />
        </main>
      </div>
    </div>
  )
}
