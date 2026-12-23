# Stands in for Google's edgetpu_compiler in the unit tests of src/backend/coral.rs, which call it
# with the same arguments: -s -o DIR MODEL.
if [ -f "$3/refuse" ]; then
    echo "Internal compiler error. Aborting!" >&2
    exit 1
elif [ -f "$3/ready" ]; then
    cp "$3/ready" "$3/model_edgetpu.tflite"
else
    cp "$4" "$3/model_edgetpu.tflite"
fi
echo "Model compiled successfully"
