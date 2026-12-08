# Use Task 2 through MobaXterm

1. Open your PEEC SSH session in MobaXterm and sign in with your own Linux account. To create a session, choose **Session → SSH** and enter the host, username and port supplied by your server administrator.
2. Follow [Run your first forecast on Linux](README.md#run-your-first-forecast-on-linux) in the SSH terminal. This creates the checkout and a virtual environment in your account. You can also open the [plain-text commands](Task2_Linux_Commands.txt).
3. Run `pwd` in the checkout and navigate to that path in the left-hand SFTP browser. Upload your measured input JSON and run the prediction command in the README.
4. Drag `forecast.json` from the SFTP pane into your Windows folder, for example `E:\PEEC\chengahn_battery\code`. To copy the whole distribution to Windows, use the complete release link in the README.
5. When returning to the project, open the SSH session, change to the checkout and run `source .venv/bin/activate`.

The [training instructions](README.md#prepare-the-data-and-train-on-linux) use the data already included in the checkout. [MobaXterm documentation](https://mobaxterm.mobatek.net/documentation.html)
