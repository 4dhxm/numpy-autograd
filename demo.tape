# Record a demo GIF with charmbracelet/vhs:
#   brew install vhs
#   vhs demo.tape          # produces demo.gif
#
# Then add to README.md just under the title:
#   ![demo](demo.gif)

Output demo.gif

Set FontSize 16
Set Width 1100
Set Height 650
Set Theme "Dracula"
Set TypingSpeed 40ms

Type "python tests/test_gradients.py"
Sleep 400ms
Enter
Sleep 4s

Type "clear"
Enter
Sleep 300ms

Type "python train.py --epochs 5 --no-visualize"
Sleep 400ms
Enter
Sleep 12s
