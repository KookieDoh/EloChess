"""Local chess puzzle player.

Install and run:
    python -m pip install flask python-chess
    python chess_puzzle_player.py

Then open http://127.0.0.1:5000 in a browser.
"""

import csv
from pathlib import Path

from flask import Flask, Response, jsonify, render_template_string, request
import chess
import chess.svg

app = Flask(__name__)

# The processed CSV should be in the same folder as this Python file.
PUZZLE_CSV = Path(__file__).with_name("chess_puzzles.csv")


def load_puzzles(csv_path: Path) -> list[dict]:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Puzzle file not found: {csv_path}. Run prepare_chess_puzzles.py first."
        )

    puzzles = []
    with csv_path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {"fen", "main_line", "target_rating"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            names = ", ".join(sorted(missing))
            raise ValueError(f"{csv_path} is missing required columns: {names}")

        for row in reader:
            main_line = (row.get("main_line") or "").strip()
            if not main_line:
                continue
            rating = float(row["target_rating"])
            puzzles.append(
                {
                    "fen": row["fen"].strip(),
                    "moves": main_line.split(),
                    "elo": int(rating) if rating.is_integer() else rating,
                }
            )

    if not puzzles:
        raise ValueError(f"No puzzles with a main line were found in {csv_path}.")
    return puzzles


PUZZLES = load_puzzles(PUZZLE_CSV)

HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Chess Puzzle Player</title>
<style>
*{box-sizing:border-box}body{margin:0;min-height:100vh;display:grid;place-items:center;padding:24px;background:#302e2b;color:#262421;font-family:Arial,sans-serif}.app{width:min(100%,1020px);display:grid;grid-template-columns:minmax(320px,660px) 320px;gap:28px;align-items:start}.board-frame{width:100%;aspect-ratio:1;padding:10px;background:#20201e;border-radius:7px;box-shadow:0 18px 45px #0008}.board{width:100%;height:100%;display:grid;grid-template-columns:repeat(8,minmax(0,1fr));grid-template-rows:repeat(8,minmax(0,1fr));overflow:hidden}.square{position:relative;width:100%;height:100%;min-width:0;min-height:0;display:flex;align-items:center;justify-content:center;cursor:pointer;user-select:none}.light{background:#ebecd0}.dark{background:#779556}.selected{box-shadow:inset 0 0 0 6px #f4d03f;z-index:1}.last{background-image:linear-gradient(#f4e04d73,#f4e04d73)}.legal:after{content:"";position:absolute;width:24%;aspect-ratio:1;border-radius:50%;background:#1937278c}.capture:after{width:76%;background:transparent;border:6px solid #1937278c}.piece{display:block;width:88%;height:88%;object-fit:contain;position:relative;z-index:2;pointer-events:none;filter:drop-shadow(0 2px 1px #0005)}.coord{position:absolute;font-size:11px;font-weight:700;opacity:.72;z-index:3}.file{right:4px;bottom:3px}.rank{left:4px;top:3px}.panel{background:#f7f7f7;border-radius:8px;padding:26px;box-shadow:0 14px 36px #0007}h1{margin:0 0 7px;font-size:28px}.intro{margin:0 0 20px;color:#666;line-height:1.45}.meta{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:20px 0}.card{padding:12px;background:#e7e6e4;border-radius:6px;text-align:center}.card small{display:block;color:#666;font-size:11px;text-transform:uppercase;font-weight:700;margin-bottom:4px}.card b{font-size:19px}button{width:100%;font:inherit;margin-top:15px;padding:12px;border:0;border-radius:5px;background:#81b64c;color:#fff;font-weight:700;cursor:pointer}button:hover{background:#719f43}.nav{display:grid;grid-template-columns:1fr 1fr;gap:10px}.nav button{background:#666}.status{margin-top:18px;min-height:74px;padding:13px;border-left:5px solid #777;background:#e7e6e4;line-height:1.4}.status strong{display:block;font-size:18px}.good{color:#287536;border-color:#55a630;background:#eaf6e8}.bad{color:#a83232;border-color:#c84343;background:#fbe8e8}.hint{font-size:12px;line-height:1.45;color:#666}@media(max-width:780px){.app{grid-template-columns:1fr}.panel{order:-1}}
</style></head><body><main class="app"><div class="board-frame"><div id="board" class="board"></div></div><section class="panel"><h1>Chess Puzzle</h1><p class="intro">Find the best move in the position.</p><div class="meta"><div class="card"><small>Turn</small><b id="turn">—</b></div><div class="card"><small>Difficulty</small><b id="elo">—</b></div></div><div class="nav"><button id="previous">Previous</button><button id="next">Next</button></div><button id="retry">Retry puzzle</button><div id="status" class="status"></div><p class="hint">Click a piece and then a highlighted destination. A wrong move does not erase your progress, so you can immediately try again.</p></section></main>
<script>
const board=document.querySelector('#board'),status=document.querySelector('#status'),turn=document.querySelector('#turn'),elo=document.querySelector('#elo');let position=null,puzzle=0,puzzleCount=0,ply=0,selected=null,legal=[],last=null,locked=false;
function tell(title,text,kind=''){status.className='status '+kind;status.innerHTML=`<strong>${title}</strong>${text}`}
async function api(path,data){const r=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)}),j=await r.json();if(!r.ok)throw Error(j.error||'Request failed');return j}
function draw(){board.innerHTML='';for(let r=0;r<8;r++)for(let c=0;c<8;c++){const sq=document.createElement('div'),name='abcdefgh'[c]+(8-r),move=legal.find(m=>m.slice(2,4)===name);sq.className=`square ${(r+c)%2?'dark':'light'}`;if(selected===name)sq.classList.add('selected');if(last&&(last.slice(0,2)===name||last.slice(2,4)===name))sq.classList.add('last');if(move){sq.classList.add('legal');if(position.pieces[name])sq.classList.add('capture')}const p=position.pieces[name];if(p){const img=document.createElement('img');img.className='piece';img.src='/piece/'+encodeURIComponent(p)+'.svg';img.alt=p;sq.appendChild(img)}if(r===7)sq.insertAdjacentHTML('beforeend',`<span class="coord file">${'abcdefgh'[c]}</span>`);if(c===0)sq.insertAdjacentHTML('beforeend',`<span class="coord rank">${8-r}</span>`);sq.onclick=()=>clickSquare(name);board.appendChild(sq)}}
async function loadPuzzle(index=puzzle){try{const j=await api('/api/load',{puzzle:index});puzzle=j.puzzle;puzzleCount=j.count;ply=j.ply;position=j;selected=null;legal=[];last=null;locked=false;turn.textContent=j.turn;elo.textContent=j.elo+' Elo';draw();tell(j.turn+' to move',j.check?'You are in check. Find the best move.':'Find the best move.')}catch(e){tell('Cannot load puzzle',e.message,'bad')}}
async function clickSquare(name){if(locked)return;if(selected){const candidates=legal.filter(m=>m.slice(2,4)===name);if(candidates.length){let move=candidates[0];if(candidates.length>1){const choice=(prompt('Promote to q, r, b, or n:','q')||'q').toLowerCase()[0];move=candidates.find(m=>m[4]===choice)||candidates[0]}try{locked=true;const j=await api('/api/move',{puzzle,ply,move});selected=null;legal=[];last=move;if(!j.correct){locked=false;draw();tell('Wrong move',`${j.user_san} is legal, but it is not the correct move. Try another move.`,'bad');return}position=j.after_user;turn.textContent=position.turn;draw();tell('Correct!',j.reply?`${j.user_san} is correct. ${j.reply_san} is the opponent's reply.`:`${j.user_san} completes the puzzle.`,'good');if(j.reply){await new Promise(resolve=>setTimeout(resolve,650));position=j.after_reply;last=j.reply;ply=j.next_ply;turn.textContent=position.turn;draw()}if(j.complete){locked=true;tell('Puzzle complete!',`You found the full line.`,'good')}else{locked=false;tell(position.turn+' to move','Find the next move in the line.')}}catch(e){locked=false;tell('Move error',e.message,'bad')}return}}const p=position.pieces[name];if(p&&p[0]===position.turnCode){selected=name;legal=position.legal.filter(m=>m.slice(0,2)===name)}else{selected=null;legal=[]}draw()}
document.querySelector('#previous').onclick=()=>loadPuzzle((puzzle-1+puzzleCount)%puzzleCount);document.querySelector('#next').onclick=()=>loadPuzzle((puzzle+1)%puzzleCount);document.querySelector('#retry').onclick=()=>loadPuzzle(puzzle);loadPuzzle();
</script></body></html>'''


def board_payload(board: chess.Board) -> dict:
    pieces = {}
    for square, piece in board.piece_map().items():
        # Prefix makes the color unambiguous in the browser: wP, bK, etc.
        pieces[chess.square_name(square)] = ("w" if piece.color else "b") + piece.symbol().upper()
    return {
        "fen": board.fen(),
        "pieces": pieces,
        "turn": "White" if board.turn else "Black",
        "turnCode": "w" if board.turn else "b",
        "check": board.is_check(),
        "legal": [move.uci() for move in board.legal_moves],
    }


def parse_best_move(board: chess.Board, text: str) -> chess.Move:
    value = text.strip()
    if not value:
        raise ValueError("Enter the puzzle's best move.")
    try:
        move = chess.Move.from_uci(value.lower())
        if move in board.legal_moves:
            return move
    except ValueError:
        pass
    try:
        return board.parse_san(value)
    except ValueError as exc:
        raise ValueError("Best move is not legal. Use UCI (e2e4) or SAN (Qh7+).") from exc


def get_puzzle(index) -> tuple[int, dict, chess.Board, list[chess.Move]]:
    if not PUZZLES:
        raise ValueError("No puzzles have been configured.")
    try:
        index = int(index)
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid puzzle number.") from exc
    if not 0 <= index < len(PUZZLES):
        raise ValueError("Puzzle number is out of range.")
    puzzle = PUZZLES[index]
    board = chess.Board(puzzle["fen"])
    line = []
    for move_number, move_text in enumerate(puzzle["moves"], start=1):
        try:
            move = parse_best_move(board, move_text)
        except ValueError as exc:
            raise ValueError(
                f"Puzzle {index + 1}, move {move_number} ({move_text!r}) is invalid: {exc}"
            ) from exc
        line.append(move)
        board.push(move)
    if not line:
        raise ValueError(f"Puzzle {index + 1} has no moves.")
    return index, puzzle, chess.Board(puzzle["fen"]), line


def board_at_ply(start: chess.Board, line: list[chess.Move], ply: int) -> chess.Board:
    if ply < 0 or ply >= len(line) or ply % 2:
        raise ValueError("Invalid position in the puzzle line.")
    board = start.copy()
    for move in line[:ply]:
        board.push(move)
    return board


@app.get("/")
def index():
    return render_template_string(HTML)


@app.get("/piece/<code>.svg")
def piece_svg(code: str):
    if len(code) != 2 or code[0] not in "wb" or code[1] not in "KQRBNP":
        return Response(status=404)
    symbol = code[1] if code[0] == "w" else code[1].lower()
    svg = chess.svg.piece(chess.Piece.from_symbol(symbol), size=100)
    return Response(svg, mimetype="image/svg+xml", headers={"Cache-Control": "public, max-age=86400"})


@app.post("/api/load")
def load_position():
    data = request.get_json(force=True)
    try:
        index, puzzle, board, _ = get_puzzle(data.get("puzzle", 0))
        result = board_payload(board)
        result.update(puzzle=index, count=len(PUZZLES), elo=puzzle["elo"], ply=0)
        return jsonify(result)
    except (KeyError, ValueError, TypeError) as exc:
        return jsonify(error=str(exc)), 400


@app.post("/api/move")
def play_move():
    data = request.get_json(force=True)
    try:
        index, puzzle, start, line = get_puzzle(data.get("puzzle"))
        ply = int(data.get("ply", 0))
        board = board_at_ply(start, line, ply)
        expected = line[ply]
        played = chess.Move.from_uci(data.get("move", ""))
        if played not in board.legal_moves:
            raise ValueError("That move is not legal in this position.")
        san = board.san(played)
        correct = played == expected
        if not correct:
            return jsonify(correct=False, user_san=san)

        board.push(played)
        after_user = board_payload(board)
        next_ply = ply + 1
        reply = None
        reply_san = None
        if next_ply < len(line):
            reply_move = line[next_ply]
            reply_san = board.san(reply_move)
            board.push(reply_move)
            reply = reply_move.uci()
            next_ply += 1

        result = {
            "correct": True,
            "user_san": san,
            "reply": reply,
            "reply_san": reply_san,
            "after_user": after_user,
            "after_reply": board_payload(board),
            "next_ply": next_ply,
            "complete": next_ply >= len(line),
            "puzzle": index,
            "elo": puzzle["elo"],
        }
        return jsonify(result)
    except (KeyError, ValueError, TypeError) as exc:
        return jsonify(error=str(exc)), 400


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
