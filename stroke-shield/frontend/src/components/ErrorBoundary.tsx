import { Component, type ErrorInfo, type ReactNode } from "react";

type Props = {
  children: ReactNode;
  /** Optional label shown in the error card (e.g. "Cardiac Page") */
  label?: string;
};

type State = {
  hasError: boolean;
  message: string;
};

export default class ErrorBoundary extends Component<Props, State> {
  state: State = { hasError: false, message: "" };

  static getDerivedStateFromError(error: unknown): State {
    const message = error instanceof Error ? error.message : String(error);
    return { hasError: true, message };
  }

  componentDidCatch(error: unknown, info: ErrorInfo) {
    // In production you'd send this to a logging service
    console.error("[ErrorBoundary]", error, info.componentStack);
  }

  handleReset = () => this.setState({ hasError: false, message: "" });

  render() {
    if (!this.state.hasError) return this.props.children;

    return (
      <div className="eb-shell">
        <div className="eb-card">
          <div className="eb-icon">⚠</div>
          <h3 className="eb-title">Something went wrong</h3>
          {this.props.label && (
            <p className="eb-label">In: {this.props.label}</p>
          )}
          <p className="eb-message">{this.state.message}</p>
          <button
            type="button"
            className="primary-btn"
            onClick={this.handleReset}
          >
            Try again
          </button>
        </div>
      </div>
    );
  }
}
