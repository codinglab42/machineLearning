# Gradient Boosting 4.6.0 fixtures

Generated on little-endian Linux from source commit
`da580ecc399ea9f14f8c4d1e528776282be18cbb` (`Add gradient boosting for
4.6.0`), using the 4.6.0 native binary serializer. Construct each model with
`n_estimators=3`, `learning_rate=0.1`, `max_depth=1`, and default remaining
parameters. Save the classifier and regressor immediately for the
`*-unfitted.bin` files. For the fitted files, use
`X=[[0],[1],[2],[3]]`, with targets `[0,1,3,5]` for regression and
`[2,2,7,7]` for classification, then save each fitted model.
