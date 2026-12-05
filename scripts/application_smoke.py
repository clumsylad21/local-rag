"""Interactive Phase H smoke driver. Keep one engine for the entire session."""
import json
from src.application import LocalRAGApplication


def main():
    app = LocalRAGApplication()
    print(f'Loaded {len(app.engine.documents)} documents, {len(app.engine.chunks)} chunks; '
          f'index startup {app.engine.startup_ms:.1f} ms')
    history = []
    while True:
        try:
            question = input('Question (/reset, /quit): ').strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question == '/quit': break
        if question == '/reset': history.clear(); print('History reset.'); continue
        if not question: continue
        try:
            report = app.ask(question, history)
        except (ValueError, OSError, RuntimeError) as error:
            print(f'Request failed: {error}'); continue
        print(json.dumps(report, indent=2, ensure_ascii=False))
        history.extend([{'role':'user','content':question},
                        {'role':'assistant','content':report['generation']['answer']}])
        # Bound stored history independently of the model's token budget.
        history = history[-32:]


if __name__ == '__main__': main()
