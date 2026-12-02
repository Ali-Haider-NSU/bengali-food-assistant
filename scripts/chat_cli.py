"""Chat with the assistant in the terminal (text only).

    python -m scripts.chat_cli          # add --debug to see intent, matches and sources

Type 'new' to start a fresh session, 'exit' to quit.
"""
import argparse

from food_assistant.chat import Router, Session


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--debug", action="store_true")
    debug = ap.parse_args().debug

    router, s = Router(), Session()
    print("বাংলা রান্নার সহকারী। 'new' = নতুন কথোপকথন, 'exit' = বের হওয়া\n")
    while True:
        try:
            text = input("আপনি: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            continue
        if text.lower() in {"exit", "quit"}:
            break
        if text.lower() == "new":
            s = Session()
            print("(নতুন কথোপকথন)\n")
            continue
        try:
            r = router.handle(text, s)
        except Exception as e:                      # keep the chat alive on API errors
            print(f"[error] {type(e).__name__}: {e}\n")
            continue
        print(f"\nসহকারী:\n{r.text}")
        for img in r.images:
            print(f"  [ছবি] {img}")
        if debug:
            print(f"\n  [debug] kind={r.kind} dish={s.dish_id} servings={s.servings} {r.debug}")
        print()


if __name__ == "__main__":
    main()
