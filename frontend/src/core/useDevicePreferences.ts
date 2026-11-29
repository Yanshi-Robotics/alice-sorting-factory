import { useCallback, useState } from 'react'

const STORAGE_KEY_MIC = 'alice_factory_mic_device_id'
const STORAGE_KEY_USER_CAM = 'alice_factory_user_cam_device_id'
const STORAGE_KEY_GAZE = 'alice_factory_gaze_enabled'

function readStorage(key: string): string {
  try {
    return window.localStorage.getItem(key) ?? ''
  } catch {
    return ''
  }
}

function writeStorage(key: string, value: string): void {
  try {
    if (value) window.localStorage.setItem(key, value)
    else window.localStorage.removeItem(key)
  } catch {
    /* ignore storage quota / private browsing */
  }
}

export function useDevicePreferences() {
  const [selectedMicDeviceId, setMicIdState] = useState<string>(() => readStorage(STORAGE_KEY_MIC))
  const [selectedUserCamDeviceId, setUserCamIdState] = useState<string>(() => readStorage(STORAGE_KEY_USER_CAM))
  const [gazeCameraEnabled, setGazeState] = useState<boolean>(() => readStorage(STORAGE_KEY_GAZE) === '1')

  const setSelectedMicDeviceId = useCallback((deviceId: string) => {
    setMicIdState(deviceId)
    writeStorage(STORAGE_KEY_MIC, deviceId)
  }, [])

  const setSelectedUserCamDeviceId = useCallback((deviceId: string) => {
    setUserCamIdState(deviceId)
    writeStorage(STORAGE_KEY_USER_CAM, deviceId)
  }, [])

  const setGazeCameraEnabled = useCallback((enabled: boolean) => {
    setGazeState(enabled)
    writeStorage(STORAGE_KEY_GAZE, enabled ? '1' : '')
  }, [])

  return {
    selectedMicDeviceId,
    setSelectedMicDeviceId,
    selectedUserCamDeviceId,
    setSelectedUserCamDeviceId,
    gazeCameraEnabled,
    setGazeCameraEnabled,
  }
}
