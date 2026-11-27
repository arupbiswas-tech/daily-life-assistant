import { useEffect, useRef, useState } from 'react'
import { api } from './api'

export type VoiceState = 'idle' | 'recording' | 'transcribing'

const MAX_SECONDS = 120

// Browsers record different formats: Chrome/Firefox webm or ogg, Safari mp4
const FORMATS: [mime: string, extension: string][] = [
  ['audio/webm;codecs=opus', 'webm'],
  ['audio/webm', 'webm'],
  ['audio/ogg;codecs=opus', 'ogg'],
  ['audio/mp4', 'mp4'],
]

/**
 * Record from the microphone, then turn the speech into text with Groq Whisper.
 * Click once to start, again to stop; `onText` receives the transcript.
 */
export function useVoiceInput(onText: (text: string) => void) {
  const [state, setState] = useState<VoiceState>('idle')
  const [seconds, setSeconds] = useState(0)
  const [error, setError] = useState<string | null>(null)
  const recorderRef = useRef<MediaRecorder | null>(null)
  const timerRef = useRef<number | undefined>(undefined)
  // Keep the latest callback without restarting anything when it changes
  const onTextRef = useRef(onText)
  useEffect(() => {
    onTextRef.current = onText
  }, [onText])

  const supported = typeof window !== 'undefined' && 'MediaRecorder' in window

  // Release the microphone if the component goes away mid-recording
  useEffect(() => () => stopTracks(recorderRef.current), [])

  async function start() {
    setError(null)
    let stream: MediaStream
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true })
    } catch {
      setError('Microphone access was blocked. Allow it in the browser to use voice input.')
      return
    }
    const [mime, extension] = FORMATS.find(([m]) => MediaRecorder.isTypeSupported(m)) ?? ['', 'webm']
    const recorder = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined)
    const chunks: Blob[] = []
    recorder.ondataavailable = (e) => e.data.size && chunks.push(e.data)
    recorder.onstop = async () => {
      window.clearInterval(timerRef.current)
      stopTracks(recorder)
      setState('transcribing')
      try {
        const audio = new Blob(chunks, { type: recorder.mimeType || mime })
        const text = await api.transcribe(audio, `recording.${extension}`)
        onTextRef.current(text)
      } catch (err) {
        setError((err as Error).message)
      } finally {
        setState('idle')
      }
    }

    recorderRef.current = recorder
    recorder.start()
    setSeconds(0)
    setState('recording')
    const startedAt = Date.now()
    timerRef.current = window.setInterval(() => {
      const elapsed = Math.floor((Date.now() - startedAt) / 1000)
      setSeconds(elapsed)
      if (elapsed >= MAX_SECONDS) recorder.stop()
    }, 250)
  }

  function stop() {
    if (recorderRef.current?.state === 'recording') recorderRef.current.stop()
  }

  return { supported, state, seconds, error, start, stop, clearError: () => setError(null) }
}

function stopTracks(recorder: MediaRecorder | null) {
  recorder?.stream.getTracks().forEach((t) => t.stop())
}
