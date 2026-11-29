export interface WaitingOutsideOverlayProps {
  message: string
  onReturnToWorkshop: () => void
}

export function WaitingOutsideOverlay({
  message,
  onReturnToWorkshop,
}: WaitingOutsideOverlayProps) {
  return (
    <aside className="waiting-outside-card" aria-label="节能待命状态">
      <div className="card-eyebrow">STANDBY // AFK POWER SAVING</div>
      <h2>工位已切回闸门外节能待命</h2>
      <p className="card-lead">{message}</p>
      <button type="button" className="primary-cyber-btn pass-ready" onClick={onReturnToWorkshop}>
        🚪 推门回到 3D 车间继续值守
      </button>
    </aside>
  )
}
