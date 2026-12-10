using System.Globalization;
using System.IO;
using UnityEngine;

public class ModelOutputRecorder : MonoBehaviour
{
    [Header("Component Inputs")]
    [SerializeField]
    private Camera outputCamera;
    [SerializeField]
    private AttentionController attentionController;

    [Header("Recording Inputs")]
    [SerializeField]
    private string scene;
    [SerializeField]
    private int imageSize = 128;
    [SerializeField]
    private int frameInterval = 10;
    
    private string dirPath;
    private int index = 0;
    private StreamWriter csv;

    void Start()
    {
        dirPath = Application.dataPath + "/../dataset/";
        string csvPath = Path.Combine(dirPath, "labels.csv");
        bool writeHeader = !File.Exists(csvPath) || new FileInfo(csvPath).Length == 0;
        csv = new StreamWriter(csvPath, true) { AutoFlush = true };
        if (writeHeader) csv.WriteLine("filename,x,y,scene");
        
        outputCamera.enabled = false;
    }

    void LateUpdate()
    {
        if (Time.frameCount % frameInterval == 0)
        {
            Capture();
            index++;
        }
    }

    void Capture()
    {
        RenderTexture rt = new RenderTexture(imageSize, imageSize, 24, RenderTextureFormat.ARGB32);
        outputCamera.targetTexture = rt;
        outputCamera.aspect = 1f;
        outputCamera.Render();

        RenderTexture.active = rt;
        Texture2D tex = new Texture2D(imageSize, imageSize, TextureFormat.RGB24, false);
        tex.ReadPixels(new Rect(0, 0, imageSize, imageSize), 0, 0);
        tex.Apply();
        RenderTexture.active = null; 
        outputCamera.targetTexture = null;

        Vector3 vp = outputCamera.WorldToViewportPoint(attentionController.GetCurrentFocus().GetFixationPoint());
        if (vp.z <= 0f || vp.x < 0f || vp.x > 1f || vp.y < 0f || vp.y > 1f) 
        { 
            Destroy(tex); 
            rt.Release(); 
            return;
        }
        
        string rel = $"images/{scene}/{index:D6}.png";
        string path = Path.Combine(dirPath, rel);
        Directory.CreateDirectory(Path.GetDirectoryName(path));
        File.WriteAllBytes(path, tex.EncodeToPNG());

        CultureInfo ci = CultureInfo.InvariantCulture;
        csv.WriteLine($"{rel},{vp.x.ToString("F5", ci)},{(1f - vp.y).ToString("F5", ci)},{scene}");
        Destroy(tex); 
        rt.Release();
    }

    void OnDestroy()
    {
        csv?.Close();
    }
}
