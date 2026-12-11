function Header() {
  return (
    <header className="site-header">
      <div className="brand">
        <span className="brand__mark">+</span>
        <span className="brand__text">
          <span>
            MediScan<span>AI</span>
          </span>
          <small className="brand__sub">Prescription Scanner</small>
        </span>
      </div>
      <div className="header-meta">
        <span className="status-dot" />
        Educational research preview
      </div>
    </header>
  );
}

export default Header;
