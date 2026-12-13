import { Component, type ErrorInfo, type ReactNode } from "react";

interface Props {
  children: ReactNode;
}

interface State {
  hasError: boolean;
  message: string;
}

export class ErrorBoundary extends Component<Props, State> {
  state: State = {
    hasError: false,
    message: "",
  };

  static getDerivedStateFromError(err: Error): State {
    return {
      hasError: true,
      message: err?.message || "Error inesperado en la interfaz",
    };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error("[VoiceStudio ErrorBoundary]", error, info.componentStack);
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="min-h-screen flex items-center justify-center bg-[#0b0e12] text-slate-100 p-6">
          <div className="max-w-lg w-full rounded-lg border border-rose-500/60 bg-[#131922] p-6 shadow-xl flex flex-col gap-4">
            <h1 className="text-base font-semibold text-rose-400">
              Se produjo un error recuperable en la interfaz
            </h1>
            <p className="text-xs font-mono break-words text-slate-300 bg-[#0b0e12] border border-slate-800 rounded p-3">
              {this.state.message}
            </p>
            <div className="flex items-center gap-3">
              <button
                type="button"
                onClick={() => this.setState({ hasError: false, message: "" })}
                className="rounded-md bg-emerald-600 hover:bg-emerald-500 px-3.5 py-1.5 text-xs font-semibold text-white cursor-pointer"
              >
                Reintentar vista
              </button>
              <button
                type="button"
                onClick={() => window.location.reload()}
                className="rounded-md border border-slate-700 bg-slate-800 hover:bg-slate-700 px-3.5 py-1.5 text-xs font-medium text-slate-200 cursor-pointer"
              >
                Recargar aplicación
              </button>
            </div>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}
